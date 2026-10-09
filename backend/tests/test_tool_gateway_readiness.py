"""Enabled gateway configuration must fail before any external dependency work."""

import importlib
from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient
from pydantic import SecretStr

from control_plane.config import settings

app_module = importlib.import_module("control_plane.app")
GATEWAY_ISSUE = (
    "TOOL_GATEWAY_SERVICE_TOKEN is required outside development when CRM tools are enabled"
)
ENABLED_FLAGS = [(True, False), (False, True), (True, True)]
MISSING_TOKENS = [None, SecretStr(""), SecretStr(" \t\r\n")]


@pytest.fixture(autouse=True)
def valid_nondevelopment_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "app_env", "staging")
    monkeypatch.setattr(settings, "secret_key", SecretStr("s" * 32))
    monkeypatch.setattr(settings, "jwt_secret_key", SecretStr("j" * 32))
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "synthetic-engine-token")
    monkeypatch.setattr(settings, "runtime_service_bearer_token", "synthetic-runtime-token")
    monkeypatch.setattr(settings, "redis_url", "redis://127.0.0.1:1/0")
    monkeypatch.setattr(settings, "cors_origins", "https://product.example.test")
    monkeypatch.setattr(settings, "call_engine_mode", "http")
    monkeypatch.setattr(settings, "post_call_mode", "disabled")
    monkeypatch.setattr(settings, "legacy_twilio_webhooks_enabled", False)
    monkeypatch.setattr(settings, "crm_tools_read_enabled", False)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", False)
    monkeypatch.setattr(settings, "tool_gateway_service_token", None)


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize(("read_enabled", "write_enabled"), ENABLED_FLAGS)
@pytest.mark.parametrize("token", MISSING_TOKENS)
def test_enabled_gateway_rejects_missing_or_blank_token(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
    read_enabled: bool,
    write_enabled: bool,
    token: SecretStr | None,
) -> None:
    monkeypatch.setattr(settings, "app_env", environment)
    monkeypatch.setattr(settings, "crm_tools_read_enabled", read_enabled)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", write_enabled)
    monkeypatch.setattr(settings, "tool_gateway_service_token", token)

    assert app_module._configuration_readiness_issues() == [GATEWAY_ISSUE]


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize(("read_enabled", "write_enabled"), ENABLED_FLAGS)
def test_enabled_gateway_accepts_configured_token_without_exposing_it(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
    read_enabled: bool,
    write_enabled: bool,
) -> None:
    monkeypatch.setattr(settings, "app_env", environment)
    monkeypatch.setattr(settings, "crm_tools_read_enabled", read_enabled)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", write_enabled)
    monkeypatch.setattr(settings, "tool_gateway_service_token", SecretStr("synthetic-private-token"))

    assert app_module._configuration_readiness_issues() == []


@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize("token", MISSING_TOKENS)
def test_disabled_gateway_does_not_require_token(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
    token: SecretStr | None,
) -> None:
    monkeypatch.setattr(settings, "app_env", environment)
    monkeypatch.setattr(settings, "tool_gateway_service_token", token)

    assert app_module._configuration_readiness_issues() == []


@pytest.mark.parametrize(("read_enabled", "write_enabled"), ENABLED_FLAGS)
@pytest.mark.parametrize("token", MISSING_TOKENS)
def test_development_gateway_preserves_existing_configuration_behavior(
    monkeypatch: pytest.MonkeyPatch,
    read_enabled: bool,
    write_enabled: bool,
    token: SecretStr | None,
) -> None:
    monkeypatch.setattr(settings, "app_env", "development")
    monkeypatch.setattr(settings, "crm_tools_read_enabled", read_enabled)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", write_enabled)
    monkeypatch.setattr(settings, "tool_gateway_service_token", token)

    assert app_module._configuration_readiness_issues() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", ["staging", "production"])
@pytest.mark.parametrize(("read_enabled", "write_enabled"), ENABLED_FLAGS)
async def test_gateway_configuration_stops_startup_before_database_or_broker(
    monkeypatch: pytest.MonkeyPatch,
    environment: str,
    read_enabled: bool,
    write_enabled: bool,
) -> None:
    monkeypatch.setattr(settings, "app_env", environment)
    monkeypatch.setattr(settings, "crm_tools_read_enabled", read_enabled)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", write_enabled)
    init_db = AsyncMock(side_effect=AssertionError("invalid configuration reached database init"))
    start_broker = AsyncMock(side_effect=AssertionError("invalid configuration reached broker"))
    monkeypatch.setattr(app_module, "init_db", init_db)
    monkeypatch.setattr(app_module.event_broker, "start", start_broker)
    app = app_module.create_app()

    with pytest.raises(RuntimeError, match="TOOL_GATEWAY_SERVICE_TOKEN") as failure:
        async with app.router.lifespan_context(app):
            pytest.fail("unsafe startup reached the serving phase")

    init_db.assert_not_awaited()
    start_broker.assert_not_awaited()
    assert "synthetic-engine-token" not in str(failure.value)
    assert "synthetic-runtime-token" not in str(failure.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(("read_enabled", "write_enabled"), ENABLED_FLAGS)
@pytest.mark.parametrize("configured", [False, True])
async def test_readiness_route_reports_gateway_configuration(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    read_enabled: bool,
    write_enabled: bool,
    configured: bool,
) -> None:
    monkeypatch.setattr(settings, "crm_tools_read_enabled", read_enabled)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", write_enabled)
    token = SecretStr("synthetic-private-token") if configured else None
    monkeypatch.setattr(settings, "tool_gateway_service_token", token)
    monkeypatch.setattr(app_module.event_broker, "readiness_issues", AsyncMock(return_value=[]))
    monkeypatch.setattr(app_module, "check_call_engine_ready", AsyncMock(return_value=[]))

    response = await client.get("/readyz")

    assert response.status_code == (200 if configured else 503)
    assert response.json() == {
        "status": "ready" if configured else "not_ready",
        "issues": [] if configured else [GATEWAY_ISSUE],
    }
    assert "synthetic-private-token" not in response.text
