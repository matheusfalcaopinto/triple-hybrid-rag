"""FastAPI application entry point."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from fastapi import Depends, FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.routing import APIRouter
from sqlalchemy import text
from sqlalchemy.engine import Connection

from control_plane.api.routers import (
    agents,
    api_keys,
    auth,
    calls,
    campaigns,
    capabilities,
    dashboard,
    establishments,
    external,
    ingest,
    integrations,
    internal_tools,
    leads,
    reports,
    runtimes,
    simulations,
    users,
    webhooks,
)
from control_plane.auth.deps import require_service_bearer
from control_plane.auth.login_limiter import login_rate_limiter
from control_plane.config import settings
from control_plane.db.session import close_db, get_engine, init_db
from control_plane.events.broker import event_broker
from control_plane.events.sse import sse_router
from control_plane.observability.metrics import metrics
from control_plane.services.api_key_service import api_key_rate_limiter
from control_plane.services.call_engine import check_call_engine_ready

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

_INSECURE_SECRET_VALUES = {
    "change-me-in-production",
    "jwt-secret-change-me",
    "dev-secret-change-in-production",
}


def _configuration_readiness_issues() -> list[str]:
    """Reject unsafe non-development configuration before serving traffic."""
    if settings.is_development:
        return []

    issues: list[str] = []
    secret_key = settings.secret_key.get_secret_value()
    jwt_secret_key = settings.jwt_secret_key.get_secret_value()

    if secret_key in _INSECURE_SECRET_VALUES or len(secret_key) < 32:
        issues.append("SECRET_KEY must be a non-default value of at least 32 characters")
    if jwt_secret_key in _INSECURE_SECRET_VALUES or len(jwt_secret_key) < 32:
        issues.append("JWT_SECRET_KEY must be a non-default value of at least 32 characters")
    if not settings.call_engine_service_bearer_token:
        issues.append("CALL_ENGINE_SERVICE_BEARER_TOKEN is required outside development")
    if not settings.runtime_service_bearer_token:
        issues.append("RUNTIME_SERVICE_BEARER_TOKEN is required outside development")
    if settings.crm_tools_read_enabled or settings.crm_tools_write_enabled:
        tool_gateway_token = settings.tool_gateway_service_token
        if tool_gateway_token is None or not tool_gateway_token.get_secret_value().strip():
            issues.append(
                "TOOL_GATEWAY_SERVICE_TOKEN is required outside development "
                "when CRM tools are enabled"
            )
    if not settings.redis_url:
        issues.append("REDIS_URL is required outside development")
    if not settings.cors_allowed_origins:
        issues.append("CORS_ORIGINS must list explicit origins outside development")
    if any("*" in origin for origin in settings.cors_allowed_origins):
        issues.append("CORS_ORIGINS must not contain wildcard origins outside development")

    if settings.is_production:
        if settings.call_engine_mode != "http":
            issues.append("CALL_ENGINE_MODE must be http in production")
        if settings.post_call_mode == "fake":
            issues.append("POST_CALL_MODE must not be fake in production")
        if settings.legacy_twilio_webhooks_enabled:
            issues.append(
                "LEGACY_TWILIO_WEBHOOKS_ENABLED must be false when OpenCall owns provider callbacks"
            )

    return issues


def _alembic_config() -> Config:
    """Build Alembic config with absolute paths for app runtime checks."""
    backend_dir = Path(__file__).resolve().parents[2]
    config = Config(str(backend_dir / "alembic.ini"))
    config.set_main_option(
        "script_location",
        str(backend_dir / "src" / "control_plane" / "migrations"),
    )
    return config


def _migration_head() -> str | None:
    """Return the configured Alembic head revision."""
    return ScriptDirectory.from_config(_alembic_config()).get_current_head()


def _current_migration_revision(connection: Connection) -> str | None:
    """Return the database's current Alembic revision for a sync connection."""
    return MigrationContext.configure(connection).get_current_revision()


async def _readiness_issues() -> list[str]:
    """Collect readiness issues for dependencies required by the control plane."""
    issues = _configuration_readiness_issues()

    try:
        engine = get_engine()
    except RuntimeError as exc:
        return [str(exc)]

    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
            current_revision = await connection.run_sync(_current_migration_revision)
    except Exception as exc:
        return [f"database check failed: {exc}"]

    try:
        head_revision = _migration_head()
    except Exception as exc:
        return [f"migration head check failed: {exc}"]

    if head_revision and current_revision != head_revision:
        issues.append(
            f"database migration revision {current_revision or 'none'} is not head {head_revision}"
        )

    issues.extend(await event_broker.readiness_issues())
    issues.extend(await check_call_engine_ready())

    return issues


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler."""
    logger.info("Starting Control Plane API...")
    configuration_issues = _configuration_readiness_issues()
    if configuration_issues:
        raise RuntimeError(
            "Unsafe control-plane configuration: " + "; ".join(configuration_issues)
        )
    await init_db()
    logger.info("Database initialized")
    try:
        await event_broker.start()
        logger.info("Event broker initialized")
        yield
    finally:
        logger.info("Shutting down Control Plane API...")
        try:
            try:
                await login_rate_limiter.close()
                logger.info("Login rate limiter closed")
            finally:
                await api_key_rate_limiter.close()
                logger.info("API key rate limiter closed")
        finally:
            try:
                await event_broker.stop()
                logger.info("Event broker stopped")
            finally:
                await close_db()
                logger.info("Database closed")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Control Plane API",
        description="Multi-tenant SaaS backend for voice agent platform",
        version="0.1.0",
        lifespan=lifespan,
        debug=settings.debug,
    )

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.is_development else settings.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Health check endpoints at root level
    @app.get("/healthz", tags=["health"])
    async def healthz() -> dict[str, str]:
        """Kubernetes-style health check endpoint."""
        return {"status": "healthy", "version": "0.1.0"}

    @app.get("/readyz", tags=["health"])
    async def readyz() -> JSONResponse:
        """Kubernetes-style readiness check endpoint."""
        issues = await _readiness_issues()
        if issues:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"status": "not_ready", "issues": issues},
            )
        return JSONResponse(content={"status": "ready", "issues": []})

    @app.get("/info", tags=["health"])
    async def info() -> dict[str, str]:
        """Application info endpoint."""
        return {"name": "control-plane", "version": "0.1.0"}

    @app.get("/health", tags=["health"])
    async def health_check() -> dict[str, str]:
        """Health check endpoint."""
        return {"status": "healthy", "version": "0.1.0"}

    @app.get("/metrics", tags=["observability"])
    async def prometheus_metrics(_: None = Depends(require_service_bearer)) -> PlainTextResponse:
        """Prometheus text exposition for bounded control-plane metrics."""
        return PlainTextResponse(
            metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    # Create API v1 router
    api_v1_router = APIRouter(prefix="/api/v1")

    # Register routers under /api/v1
    api_v1_router.include_router(auth.router, prefix="/auth", tags=["auth"])
    api_v1_router.include_router(users.router, tags=["users"])
    api_v1_router.include_router(api_keys.router, tags=["api-keys"])
    api_v1_router.include_router(establishments.router, prefix="/establishments", tags=["establishments"])
    api_v1_router.include_router(agents.router, tags=["agents"])
    api_v1_router.include_router(runtimes.router, tags=["runtimes"])
    api_v1_router.include_router(calls.router, prefix="/calls", tags=["calls"])
    api_v1_router.include_router(leads.router, prefix="/leads", tags=["leads"])
    api_v1_router.include_router(campaigns.router, prefix="/campaigns", tags=["campaigns"])
    api_v1_router.include_router(simulations.router, tags=["simulations"])
    api_v1_router.include_router(capabilities.router, tags=["capabilities"])
    api_v1_router.include_router(dashboard.router, prefix="/dashboard", tags=["dashboard"])
    api_v1_router.include_router(reports.router, prefix="/reports", tags=["reports"])
    api_v1_router.include_router(external.router, tags=["external"])
    api_v1_router.include_router(integrations.router, tags=["integrations"])
    api_v1_router.include_router(webhooks.router, prefix="/webhooks", tags=["webhooks"])
    api_v1_router.include_router(ingest.router, prefix="/ingest", tags=["ingest"])
    api_v1_router.include_router(internal_tools.router, prefix="/internal", tags=["internal"])
    api_v1_router.include_router(sse_router, prefix="/events", tags=["events"])

    # Include the API v1 router
    app.include_router(api_v1_router)
    app.include_router(ingest.v2_router, prefix="/api/v2/ingest", tags=["ingest-v2"])

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "control_plane.app:app",
        host=settings.host,
        port=settings.port,
        reload=settings.is_development,
    )
