"""API endpoint tests."""

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr


class TestHealthEndpoints:
    """Test health check endpoints."""

    @pytest.mark.asyncio
    async def test_healthz(self, client: AsyncClient):
        """Test health endpoint."""
        response = await client.get("/healthz")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    @pytest.mark.asyncio
    async def test_readyz(self, client: AsyncClient):
        """Test readiness endpoint."""
        response = await client.get("/readyz")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data

    @pytest.mark.asyncio
    async def test_readyz_fails_when_call_engine_is_disabled(self, client: AsyncClient, monkeypatch):
        """Test readiness fails closed when the configured call engine is unavailable."""
        from control_plane.config import settings

        monkeypatch.setattr(settings, "call_engine_mode", "disabled")

        response = await client.get("/readyz")

        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "not_ready"
        assert "call engine is disabled" in data["issues"]

    @pytest.mark.asyncio
    async def test_readyz_rejects_default_secrets_outside_development(
        self,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Staging must not become ready with repository default credentials."""
        from control_plane.config import settings

        monkeypatch.setattr(settings, "app_env", "staging")
        monkeypatch.setattr(settings, "secret_key", SecretStr("change-me-in-production"))
        monkeypatch.setattr(settings, "jwt_secret_key", SecretStr("jwt-secret-change-me"))
        monkeypatch.setattr(settings, "call_engine_service_bearer_token", "")
        monkeypatch.setattr(settings, "runtime_service_bearer_token", "")

        response = await client.get("/readyz")

        assert response.status_code == 503
        issues = response.json()["issues"]
        assert any("SECRET_KEY" in issue for issue in issues)
        assert any("JWT_SECRET_KEY" in issue for issue in issues)
        assert any("CALL_ENGINE_SERVICE_BEARER_TOKEN" in issue for issue in issues)
        assert any("RUNTIME_SERVICE_BEARER_TOKEN" in issue for issue in issues)

    @pytest.mark.asyncio
    async def test_readyz_rejects_fake_adapters_in_production(
        self,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Production readiness must fail closed for fake engine/post-call modes."""
        from control_plane.config import settings

        monkeypatch.setattr(settings, "app_env", "production")
        monkeypatch.setattr(settings, "secret_key", SecretStr("s" * 32))
        monkeypatch.setattr(settings, "jwt_secret_key", SecretStr("j" * 32))
        monkeypatch.setattr(settings, "call_engine_service_bearer_token", "engine-token")
        monkeypatch.setattr(settings, "runtime_service_bearer_token", "runtime-token")
        monkeypatch.setattr(settings, "call_engine_mode", "fake")
        monkeypatch.setattr(settings, "post_call_mode", "fake")
        monkeypatch.setattr(settings, "legacy_twilio_webhooks_enabled", True)

        response = await client.get("/readyz")

        assert response.status_code == 503
        issues = response.json()["issues"]
        assert "CALL_ENGINE_MODE must be http in production" in issues
        assert "POST_CALL_MODE must not be fake in production" in issues
        assert any("LEGACY_TWILIO_WEBHOOKS_ENABLED" in issue for issue in issues)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cors_origins", ["", "*", "https://*.example.com"])
    async def test_readyz_rejects_empty_or_wildcard_cors_outside_development(
        self,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
        cors_origins: str,
    ) -> None:
        """Staging readiness must require explicit CORS origins."""
        from control_plane.config import settings

        monkeypatch.setattr(settings, "app_env", "staging")
        monkeypatch.setattr(settings, "secret_key", SecretStr("s" * 32))
        monkeypatch.setattr(settings, "jwt_secret_key", SecretStr("j" * 32))
        monkeypatch.setattr(settings, "call_engine_service_bearer_token", "engine-token")
        monkeypatch.setattr(settings, "runtime_service_bearer_token", "runtime-token")
        monkeypatch.setattr(settings, "cors_origins", cors_origins)

        response = await client.get("/readyz")

        assert response.status_code == 503
        issues = response.json()["issues"]
        assert any("CORS_ORIGINS" in issue for issue in issues)

    @pytest.mark.asyncio
    async def test_lifespan_aborts_for_unsafe_non_development_config(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Unsafe staging configuration must fail fast during application startup."""
        from control_plane.app import create_app
        from control_plane.config import settings

        monkeypatch.setattr(settings, "app_env", "staging")
        monkeypatch.setattr(settings, "secret_key", SecretStr("s" * 32))
        monkeypatch.setattr(settings, "jwt_secret_key", SecretStr("j" * 32))
        monkeypatch.setattr(settings, "call_engine_service_bearer_token", "engine-token")
        monkeypatch.setattr(settings, "runtime_service_bearer_token", "runtime-token")
        monkeypatch.setattr(settings, "cors_origins", "")

        unsafe_app = create_app()

        with pytest.raises(RuntimeError, match="CORS_ORIGINS"):
            async with unsafe_app.router.lifespan_context(unsafe_app):
                pass

    @pytest.mark.asyncio
    async def test_staging_cors_uses_env_allowlist(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Staging CORS must use CORS_ORIGINS instead of repository placeholders."""
        from control_plane.app import create_app
        from control_plane.config import settings

        monkeypatch.setattr(settings, "app_env", "staging")
        monkeypatch.setattr(settings, "cors_origins", "https://app.staging.example")
        app = create_app()

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as cors_client:
            allowed_response = await cors_client.options(
                "/healthz",
                headers={
                    "Origin": "https://app.staging.example",
                    "Access-Control-Request-Method": "GET",
                },
            )
            placeholder_response = await cors_client.options(
                "/healthz",
                headers={
                    "Origin": "https://app.example.com",
                    "Access-Control-Request-Method": "GET",
                },
            )

        assert allowed_response.status_code == 200
        assert allowed_response.headers["access-control-allow-origin"] == (
            "https://app.staging.example"
        )
        assert placeholder_response.status_code == 400
        assert "access-control-allow-origin" not in placeholder_response.headers

    @pytest.mark.asyncio
    async def test_development_cors_remains_permissive(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Development keeps permissive CORS for local frontend iteration."""
        from control_plane.app import create_app
        from control_plane.config import settings

        monkeypatch.setattr(settings, "app_env", "development")
        monkeypatch.setattr(settings, "cors_origins", "")
        app = create_app()

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as cors_client:
            response = await cors_client.options(
                "/healthz",
                headers={
                    "Origin": "https://any-local-origin.example",
                    "Access-Control-Request-Method": "GET",
                },
            )

        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == (
            "https://any-local-origin.example"
        )

    @pytest.mark.asyncio
    async def test_info(self, client: AsyncClient):
        """Test info endpoint."""
        response = await client.get("/info")

        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data


class TestAuthEndpoints:
    """Test authentication endpoints."""

    @pytest.mark.asyncio
    async def test_login_invalid_credentials(self, client: AsyncClient):
        """Test login with invalid credentials."""
        response = await client.post(
            "/api/v1/auth/login",
            json={
                "email": "nonexistent@example.com",
                "password": "wrong_password",
            },
        )

        # Should fail with 401 or 400
        assert response.status_code in [400, 401, 422]

    @pytest.mark.asyncio
    async def test_forgot_password(self, client: AsyncClient):
        """Test forgot password endpoint."""
        response = await client.post(
            "/api/v1/auth/forgot-password",
            json={
                "email": "test@example.com",
            },
        )

        assert response.status_code == 501
        assert response.json()["detail"]["code"] == "capability_unavailable"
        assert response.json()["detail"]["capability"] == "auth.password_reset"


class TestProtectedEndpoints:
    """Test protected endpoints require authentication."""

    @pytest.mark.asyncio
    async def test_establishments_requires_auth(self, client: AsyncClient):
        """Test establishments endpoint requires auth."""
        response = await client.get("/api/v1/establishments")

        assert response.status_code in [401, 403]

    @pytest.mark.asyncio
    async def test_agents_requires_auth(self, client: AsyncClient):
        """Test agents endpoint requires auth."""
        # Agents are nested under establishments
        response = await client.get("/api/v1/establishments/test-id/agents")

        assert response.status_code in [401, 403]

    @pytest.mark.asyncio
    async def test_calls_requires_auth(self, client: AsyncClient):
        """Test calls endpoint requires auth."""
        response = await client.get("/api/v1/calls")

        assert response.status_code in [401, 403]


class TestOpenAPI:
    """Test generated OpenAPI paths."""

    @pytest.mark.asyncio
    async def test_no_rag_paths(self, client: AsyncClient):
        """Test that the API does not expose /api/v1/rag routes."""
        response = await client.get("/openapi.json")

        assert response.status_code == 200
        paths = response.json()["paths"]
        assert not any(path.startswith("/api/v1/rag") for path in paths)
