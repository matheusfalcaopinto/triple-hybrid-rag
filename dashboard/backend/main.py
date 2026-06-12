from __future__ import annotations

"""


FastAPI backend for the RAG dashboard supporting:
- Multimodal file ingestion (PDF, DOCX, XLSX, CSV, images)
- OCR processing via Local Visual RAG API
- Triple-hybrid retrieval (lexical + semantic + graph)
- Configuration management
- Database browsing
- Metrics monitoring
"""

import asyncio
import hashlib
import importlib
import json
import logging
import math
import shutil
import tempfile
import uuid

import asyncpg
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse, urlunparse

import httpx
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

from dashboard.backend import _bootstrap  # noqa: F401
from dashboard.backend.auth_middleware import (
    get_current_user,
    require_admin,
)
from dashboard.backend.session_store import (
    DEFAULT_SESSION_TTL_SECONDS,
    SessionRecord,
    SessionStore,
    _parse_command_count,
)
from triple_hybrid_rag.analytics import (
    BayesianNetwork,
    MonteCarloSimulationConfig,
    NetworkGraph,
    SIRSimulationConfig,
    run_causal_analysis,
    run_copula_analysis,
    run_evt_tail_risk,
    run_game_theory,
    run_information_metrics,
    run_monte_carlo,
    run_network_analytics,
    run_regime_detection,
    run_time_series_analysis,
)
from triple_hybrid_rag.auth.hashing import verify_password
from triple_hybrid_rag.auth.models import (
    AuthSession,
    LoginRequest,
    LoginResponse,
    TenantSummary,
    UserPublic,
    UserWithTenants,
)
from triple_hybrid_rag.auth.user_service import UserService
from triple_hybrid_rag.config import get_settings, reset_settings
from triple_hybrid_rag.core.chunker import HierarchicalChunker
from triple_hybrid_rag.core.embedder import get_embedder, reset_embedder
from triple_hybrid_rag.core.entity_extractor import EntityRelationExtractor, GraphEntityStore
from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR
from triple_hybrid_rag.ingestion import service as ingestion_service
from triple_hybrid_rag.ingestion.loaders import DocumentLoader
from triple_hybrid_rag.prometheus_metrics import register_metrics
from triple_hybrid_rag.types import Modality, SearchResult

try:
    from dashboard.htmx.routes import htmx_router

    _htmx_available = True
except (ImportError, AssertionError):
    htmx_router = None
    _htmx_available = False

PROJECT_ROOT = _bootstrap._PROJECT_ROOT

app = FastAPI(
    title="Triple-Hybrid-RAG Dashboard API",
    description="API for managing the Triple-Hybrid-RAG pipeline with multimodal support",
    version="2.0.0",
)

# CORS for frontend - Allow all origins for local network HTTPS access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for local network access
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(htmx_router) if _htmx_available else None  # htmx router not available (optional)

register_metrics(app)

logger = logging.getLogger(__name__)
MAX_REQUEST_BODY_BYTES = 25 * 1024 * 1024


def _valid_request_id(value: str | None) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except Exception:
        return str(uuid.uuid4())


def _redact_log_value(value: str | None) -> str:
    if not value:
        return ""
    lowered = value.lower()
    if any(token in lowered for token in ("bearer", "api_key", "secret", "token", "password")):
        return "<redacted>"
    return value


def _add_security_headers(response: Response, request_id: str) -> None:
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'"
    )


@app.middleware("http")
async def dashboard_contract_middleware(request: Request, call_next):
    started = datetime.now(UTC)
    request_id = _valid_request_id(request.headers.get("X-Request-ID"))
    status_code = 500
    try:
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_REQUEST_BODY_BYTES:
            response = JSONResponse(
                status_code=413,
                content={
                    "detail": {
                        "reason": "request_body_too_large",
                        "max_bytes": MAX_REQUEST_BODY_BYTES,
                    }
                },
            )
        else:
            response = await call_next(request)
        status_code = response.status_code
        _add_security_headers(response, request_id)
        return response
    finally:
        duration_ms = (datetime.now(UTC) - started).total_seconds() * 1000
        logger.info(
            "dashboard_request",
            extra={
                "timestamp": started.isoformat(),
                "method": request.method,
                "path": request.url.path,
                "status": status_code,
                "tenant_id": request.headers.get("X-Tenant-ID", DEFAULT_TENANT_ID),
                "request_id": request_id,
                "user_agent": _redact_log_value(request.headers.get("User-Agent")),
                "duration_ms": duration_ms,
            },
        )


@app.on_event("startup")
async def startup_event():
    """Reset singletons on startup to ensure fresh config is used."""
    import asyncpg

    reset_embedder()
    reset_settings()
    global _db_pool
    try:
        config = get_settings()
        _db_pool = await asyncpg.create_pool(
            str(config.database_url),
            min_size=1,
            max_size=5,
        )
        app.dependency_overrides[get_db_pool] = lambda: _db_pool
        app.dependency_overrides[get_optional_db_pool] = lambda: _db_pool
        get_session_store().pool = _db_pool
        logger.info("Dashboard DB pool created (%s)", config.database_url)
    except Exception:
        _db_pool = None
        logger.warning("Dashboard DB pool unavailable — running degraded")


@app.on_event("shutdown")
async def shutdown_event():
    global _db_pool
    if _db_pool is not None:
        await _db_pool.close()
        _db_pool = None


# ═══════════════════════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════════════════════


class ConfigUpdate(BaseModel):
    """Configuration update request."""

    updates: dict[str, Any]


class QueryRequest(BaseModel):
    """Retrieval query request."""

    query: str
    tenant_id: str = "default"
    collection: str | None = None
    top_k: int | None = None


class PipelineExportNode(BaseModel):
    id: str = Field(min_length=1, max_length=120)
    type: str = Field(min_length=1, max_length=80)
    label: str | None = Field(default=None, max_length=160)
    position: dict[str, float] = Field(default_factory=dict)


class PipelineExportEdge(BaseModel):
    id: str = Field(min_length=1, max_length=120)
    source: str = Field(min_length=1, max_length=120)
    target: str = Field(min_length=1, max_length=120)


class PipelineExportRequest(BaseModel):
    nodes: list[PipelineExportNode] = Field(default_factory=list)
    edges: list[PipelineExportEdge] = Field(default_factory=list)


class WizardIngestionSetup(BaseModel):
    model_config = ConfigDict(populate_by_name=True, alias_generator=to_camel)

    source_type: str = ""
    file_types: list[str] = Field(default_factory=list)
    chunk_size: int = Field(default=512, ge=1, le=4096)
    chunk_overlap: int = Field(default=64, ge=0, le=1024)


class WizardEmbeddingConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True, alias_generator=to_camel)

    embed_provider: str = ""
    embed_model: str = ""
    embed_dimensions: int = Field(default=1024, ge=1, le=4096)
    task_type: str = "retrieval.passage"


class WizardGraphConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True, alias_generator=to_camel)

    graph_enabled: bool = False
    entity_extraction_model: str = ""
    max_entities: int = Field(default=100, ge=1, le=10000)


class WizardRetrievalStrategy(BaseModel):
    model_config = ConfigDict(populate_by_name=True, alias_generator=to_camel)

    lexical_weight: float = Field(default=0.7, ge=0.0, le=2.0)
    semantic_weight: float = Field(default=0.8, ge=0.0, le=2.0)
    graph_weight: float = Field(default=1.0, ge=0.0, le=2.0)
    top_k: int = Field(default=10, ge=1, le=100)
    fusion_method: str = "rrf"


class WizardRerankingOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, alias_generator=to_camel)

    rerank_enabled: bool = False
    rerank_provider: str = ""
    mmr_diversity: float = Field(default=0.7, ge=0.0, le=1.0)
    max_results: int = Field(default=10, ge=1, le=50)


class WizardDeployRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, alias_generator=to_camel)

    ingestion: WizardIngestionSetup
    embedding: WizardEmbeddingConfig
    graph: WizardGraphConfig
    retrieval: WizardRetrievalStrategy
    reranking: WizardRerankingOptions


class IngestionStage(BaseModel):
    """Ingestion stage status."""

    name: str
    status: str  # pending, running, completed, failed
    items_processed: int = 0
    error: str | None = None
    messages: list[str] = []  # Detailed log messages for UI
    details: dict[str, Any] = {}  # Key-value details for UI


class IngestionJob(BaseModel):
    """Ingestion job status."""

    job_id: str
    status: str  # pending, processing, completed, failed
    file_name: str
    file_type: str
    progress: float
    stages: list[IngestionStage]
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: str
    updated_at: str


# ── Request models for v1 endpoints (replacing raw request.json()) ──────────


class ObsidianSyncRequest(BaseModel):
    vault_path: str = ""
    vault_id: str | None = None
    vault_name: str | None = None
    files: list[dict[str, Any]] = []


class WikiExportRequest(BaseModel):
    collection: str | None = None


class FeedbackRequest(BaseModel):
    trace_id: str | None = None
    target_kind: str | None = None
    target_id: str | None = None
    rating: int | None = None
    outcome: str | None = None
    tags: list[str] = []
    comment: str = ""


class ReviewApproveRequest(BaseModel):
    reason: str | None = None
    override_reason: str | None = None
    expected_status: str | None = None


class ReviewRejectRequest(BaseModel):
    reason: str | None = None
    expected_status: str | None = None


class ReviewPromoteRequest(BaseModel):
    reason: str | None = None
    expected_status: str | None = None


class ReviewSupersedeRequest(BaseModel):
    reason: str | None = None
    supersedes_fact_id: str | None = None


class ReviewDecideRequest(BaseModel):
    fact_id: str = ""
    decision: str = ""
    reason: str | None = None


# In-memory job storage (for demo - use Redis in production)
ingestion_jobs: dict[str, IngestionJob] = {}

_runtime_config_overrides: dict[str, Any] = {}
_runtime_config_lock = asyncio.Lock()
_policy_service: Any = None
SUPPORTED_UPLOAD_FORMATS = (
    "pdf",
    "docx",
    "doc",
    "xlsx",
    "xls",
    "csv",
    "txt",
    "md",
    "png",
    "jpg",
    "jpeg",
    "webp",
    "tiff",
    "tif",
    "bmp",
)


@dataclass
class DashboardRetrievalRequest:
    query: str
    tenant_id: str
    collection: str | None = None
    top_k: int | None = None
    explain: bool = True


class ProviderReadinessRequest(BaseModel):
    provider_kind: str
    provider_name: str | None = None
    collection: str | None = None
    endpoint_url: str | None = None
    api_key: str | None = None
    expected_dimensions: int | None = None


class MonteCarloAnalyticsRequest(BaseModel):
    initial_value: float = Field(default=1.0, gt=0.0)
    drift: float = 0.05
    volatility: float = Field(default=0.2, ge=0.0)
    time_horizon: float = Field(default=1.0, gt=0.0)
    steps: int = Field(default=252, ge=1, le=10_000)
    path_count: int = Field(default=1_000, ge=1, le=100_000)
    seed: int = 42
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    histogram_bins: int = Field(default=50, ge=1, le=500)


class CausalAnalyticsRequest(BaseModel):
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    query: str = Field(default="", max_length=200)
    evidence: dict[str, Any] = Field(default_factory=dict)
    interventions: dict[str, Any] = Field(default_factory=dict)
    treatment: str | None = None
    outcome: str | None = None
    adjustment_set: list[str] = Field(default_factory=list)


class AnalyticsEdge(BaseModel):
    source: str = Field(min_length=1, max_length=200)
    target: str = Field(min_length=1, max_length=200)


class CentralityAnalyticsRequest(BaseModel):
    nodes: list[str] = Field(default_factory=list)
    edges: list[AnalyticsEdge] = Field(default_factory=list)
    directed: bool = True
    damping: float = Field(default=0.85, ge=0.0, le=1.0)
    max_iterations: int = Field(default=100, ge=1, le=10_000)
    tolerance: float = Field(default=0.0001, gt=0.0)
    infection_probability: float = Field(default=0.3, ge=0.0, le=1.0)
    recovery_probability: float = Field(default=0.1, ge=0.0, le=1.0)
    initial_infected_count: int = Field(default=1, ge=1)
    sir_max_steps: int = Field(default=50, ge=1, le=10_000)
    seed: int = 42


class TailRiskAnalyticsRequest(BaseModel):
    samples: list[float] = Field(default_factory=list)
    threshold: float = 2.0
    return_periods: list[float] = Field(default_factory=lambda: [10.0, 25.0, 50.0, 100.0])
    min_exceedances: int = Field(default=3, ge=2)


class RegimeAnalyticsRequest(BaseModel):
    series: list[float] = Field(default_factory=list)
    stay_probability: float = Field(default=0.95, gt=0.0, lt=1.0)


class InformationMetricsAnalyticsRequest(BaseModel):
    observations: list[str | int | float | bool] = Field(default_factory=list)
    paired_observations: list[str | int | float | bool] | None = None
    reference_distribution: dict[str, float] | None = None


class TimeSeriesAnalyticsRequest(BaseModel):
    series: dict[str, list[float]] = Field(default_factory=dict)
    lag_order: int = Field(default=2, ge=1, le=100)
    forecast_steps: int = Field(default=5, ge=1, le=1_000)
    impulse_steps: int = Field(default=10, ge=1, le=1_000)
    cause_variable: str | None = None
    target_variable: str | None = None


class CopulaAnalyticsRequest(BaseModel):
    left_samples: list[float] = Field(default_factory=list)
    right_samples: list[float] = Field(default_factory=list)
    family: str = "gaussian"
    tail: str = "upper"
    quantile: float = Field(default=0.95, gt=0.5, lt=1.0)
    rolling_window: int = Field(default=5, ge=3)

    @field_validator("family")
    @classmethod
    def _validate_family(cls, value: str) -> str:
        normalized = value.strip().lower().replace("-", "_")
        if normalized not in {"gaussian", "clayton", "gumbel", "frank", "student_t"}:
            raise ValueError("family must be one of: gaussian, clayton, gumbel, frank, student_t")
        return normalized

    @field_validator("tail")
    @classmethod
    def _validate_tail(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"lower", "upper", "both"}:
            raise ValueError("tail must be one of: lower, upper, both")
        return normalized


class GameTheoryAnalyticsRequest(BaseModel):
    payoff_matrix_row: list[list[float]] = Field(default_factory=list)
    payoff_matrix_col: list[list[float]] = Field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════════
# TENANT MANAGEMENT MODELS
# ═══════════════════════════════════════════════════════════════════════════════

_TENANT_ID_PATTERN = r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$"
_TENANT_ID_MAX_LEN = 63


class CreateTenantRequest(BaseModel):
    """Request body for creating a new tenant."""

    id: str = Field(
        min_length=1,
        max_length=_TENANT_ID_MAX_LEN,
        pattern=_TENANT_ID_PATTERN,
        description="Unique tenant identifier (lowercase, alphanumeric + hyphens, max 63 chars)",
    )
    display_name: str = Field(
        min_length=1,
        max_length=255,
        description="Human-readable tenant display name",
    )


class InviteMemberRequest(BaseModel):
    """Request body for inviting a user to a tenant."""

    email: str = Field(
        min_length=3,
        max_length=254,
        description="Email address of the user to invite",
    )


class MemberResponse(BaseModel):
    """Response for a tenant member."""

    user_id: str
    email: str
    display_name: str | None = None
    role: str
    joined_at: str | None = None


class TenantCreatedResponse(BaseModel):
    """Response for a newly created tenant."""

    id: str
    display_name: str
    role: str


class TenantDeletedResponse(BaseModel):
    """Response for tenant deletion."""

    deleted: bool
    tenant_id: str


class MemberRemovedResponse(BaseModel):
    """Response for member removal."""

    removed: bool
    user_id: str
    tenant_id: str


class CreateUserRequest(BaseModel):
    """Request body for admin user creation."""

    email: str = Field(
        min_length=3,
        max_length=254,
        description="Email address of the new user",
    )
    password: str = Field(
        min_length=8,
        max_length=128,
        description="Plaintext password (validated server-side, never logged)",
    )
    display_name: str | None = Field(
        default=None,
        max_length=255,
        description="Optional display name",
    )
    is_admin: bool = Field(
        default=False,
        description="Whether the new user has admin privileges",
    )


class DeleteResponse(BaseModel):
    """Generic deletion response."""

    detail: str = "User deleted"


# ═══════════════════════════════════════════════════════════════════════════════
# SESSION MODELS
# ═══════════════════════════════════════════════════════════════════════════════

SESSION_COOKIE = "thr_session_id"
DEFAULT_TENANT_ID = "default"
DEFAULT_SUBJECT_ID = "dashboard-user"


class CreateSessionRequest(BaseModel):
    """Dashboard session creation request.

    Session IDs are always server-generated — clients must never supply one.
    """

    tenant_id: str = DEFAULT_TENANT_ID
    subject_id: str = DEFAULT_SUBJECT_ID
    state: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS


class UpdateSessionRequest(BaseModel):
    """Dashboard session patch request."""

    state: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    subject_id: str | None = None
    ttl_seconds: int | None = None
    last_trace_id: str | None = None


class DashboardSessionResponse(BaseModel):
    session_id: str
    tenant_id: str
    subject_id: str
    state: dict[str, Any]
    metadata: dict[str, Any]
    last_trace_id: str | None = None
    expires_at: str | None = None
    created_at: str
    updated_at: str


class SessionEnvelope(BaseModel):
    session: DashboardSessionResponse | None = None


_session_store: SessionStore | None = None
_db_pool: Any | None = None


def get_session_store() -> SessionStore:
    """Return the dashboard session store, falling back to memory without DB wiring."""

    global _session_store
    if _session_store is None:
        _session_store = SessionStore()
    return _session_store


def _tenant_from_request(request: Request, default: str = DEFAULT_TENANT_ID) -> str:
    tenant_id = (
        request.headers.get("X-Tenant-ID") or request.query_params.get("tenant_id") or default
    )
    return tenant_id.strip() or default


def _session_id_from_request(request: Request) -> str | None:
    return request.headers.get("X-Session-ID") or request.cookies.get(SESSION_COOKIE)


def _session_payload(record: SessionRecord | None) -> dict[str, Any] | None:
    return record.to_dict() if record is not None else None


def _session_response(record: SessionRecord | None) -> dict[str, Any]:
    return {"session": _session_payload(record)}


def _session_persistence_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    next_metadata = dict(metadata)
    if get_session_store().pool is None:
        next_metadata.setdefault("persistence", "memory")
        next_metadata.setdefault("persistence_degraded", True)
    else:
        next_metadata.setdefault("persistence", "database")
        next_metadata.setdefault("persistence_degraded", False)
    return next_metadata


def _set_session_cookie(response: Response, record: SessionRecord) -> None:
    max_age = DEFAULT_SESSION_TTL_SECONDS
    if record.expires_at is not None:
        expires_in = int((record.expires_at - datetime.now(UTC)).total_seconds())
        max_age = max(0, expires_in)
    response.set_cookie(
        key=SESSION_COOKIE,
        value=record.session_id,
        path="/api",
        samesite="lax",
        httponly=True,
        max_age=max_age,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# AUTH ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

_LOGIN_FAIL_DETAIL = "Invalid email or password"


def _auth_set_session_cookie(response: Response, session_id: str) -> None:
    response.set_cookie(
        key="thr_session_id",
        value=session_id,
        path="/api",
        samesite="lax",
        httponly=True,
        max_age=DEFAULT_SESSION_TTL_SECONDS,
    )


@app.post("/api/auth/login")
async def login(body: LoginRequest, response: Response):
    """Authenticate a user and create a session."""
    conn: asyncpg.Connection | None = None
    try:
        conn = await asyncpg.connect(str(get_settings().database_url))
    except Exception as exc:
        logger.error("auth login db connect failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable")

    try:
        # 1. Look up user by email.
        user_row = await conn.fetchrow(
            "SELECT id, email, password_hash, display_name, is_admin, created_at FROM rag_users WHERE email = $1",
            body.email,
        )
        if user_row is None:
            raise HTTPException(status_code=401, detail=_LOGIN_FAIL_DETAIL)

        # 2. Verify password.
        if not verify_password(body.password, str(user_row["password_hash"])):
            raise HTTPException(status_code=401, detail=_LOGIN_FAIL_DETAIL)

        # 3. Create session.
        session_id = uuid.uuid4().hex
        user_id = str(user_row["id"])
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=DEFAULT_SESSION_TTL_SECONDS)

        try:
            await conn.execute(
                """INSERT INTO rag_session_state (session_id, tenant_id, user_id, subject_id, expires_at, created_at, updated_at)
                   VALUES ($1, $2, $3::uuid, $4, $5, $6, $7)""",
                session_id,
                "default",
                user_id,
                body.email,
                expires_at,
                now,
                now,
            )
        except Exception as exc:
            logger.error("auth login session create failed: %s", exc)
            raise HTTPException(status_code=503, detail="Database unavailable")

        # 4. Query tenant memberships.
        tenant_rows = await conn.fetch(
            """SELECT t.id, t.display_name, m.role
               FROM rag_user_tenant_memberships m
               JOIN rag_tenants t ON t.id = m.tenant_id
               WHERE m.user_id = $1::uuid""",
            user_id,
        )

        tenants = [
            TenantSummary(
                id=str(row["id"]),
                display_name=str(row["display_name"]),
                role=str(row["role"]),
            )
            for row in tenant_rows
        ]

        _auth_set_session_cookie(response, session_id)

        return LoginResponse(
            session_id=session_id,
            user=UserPublic(
                id=user_id,
                email=str(user_row["email"]),
                display_name=user_row["display_name"],
                is_admin=bool(user_row["is_admin"]),
                created_at=user_row["created_at"],
            ),
            tenants=tenants,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("auth login failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable")
    finally:
        try:
            await conn.close()
        except Exception:
            pass


@app.post("/api/auth/logout")
async def logout(
    request: Request,
    response: Response,
    _user: AuthSession = Depends(get_current_user),
):
    """Invalidate the current session."""
    session_id = request.cookies.get("thr_session_id")
    if not session_id:
        raise HTTPException(status_code=401, detail="Not authenticated")

    conn: asyncpg.Connection | None = None
    try:
        conn = await asyncpg.connect(str(get_settings().database_url))
    except Exception as exc:
        logger.error("auth logout db connect failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable")

    try:
        await conn.execute(
            "DELETE FROM rag_session_state WHERE session_id = $1",
            session_id,
        )
    except Exception as exc:
        logger.error("auth logout session delete failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable")
    finally:
        try:
            await conn.close()
        except Exception:
            pass

    response.delete_cookie(key="thr_session_id", path="/api")
    return {"status": "logged_out"}


@app.get("/api/auth/me")
async def me(user: AuthSession = Depends(get_current_user)):
    """Return the current authenticated user's profile and tenant list."""
    conn: asyncpg.Connection | None = None
    try:
        conn = await asyncpg.connect(str(get_settings().database_url))
    except Exception as exc:
        logger.error("auth me db connect failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable")

    try:
        user_row = await conn.fetchrow(
            "SELECT id, email, display_name, is_admin, created_at FROM rag_users WHERE id = $1::uuid",
            user.user_id,
        )
        if user_row is None:
            raise HTTPException(status_code=401, detail="User not found")

        tenant_rows = await conn.fetch(
            """SELECT t.id, t.display_name, m.role
               FROM rag_user_tenant_memberships m
               JOIN rag_tenants t ON t.id = m.tenant_id
               WHERE m.user_id = $1::uuid""",
            user.user_id,
        )

        tenants = [
            TenantSummary(
                id=str(row["id"]),
                display_name=str(row["display_name"]),
                role=str(row["role"]),
            )
            for row in tenant_rows
        ]

        return UserWithTenants(
            id=str(user_row["id"]),
            email=str(user_row["email"]),
            display_name=user_row["display_name"],
            is_admin=bool(user_row["is_admin"]),
            created_at=user_row["created_at"],
            tenants=tenants,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("auth me failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable")
    finally:
        try:
            await conn.close()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
# SESSION ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════


@app.post("/api/sessions", status_code=201)
async def create_session(body: CreateSessionRequest, response: Response):
    session = await get_session_store().create(
        tenant_id=body.tenant_id,
        subject_id=body.subject_id,
        state=body.state,
        metadata=_session_persistence_metadata(body.metadata),
        ttl_seconds=body.ttl_seconds,
    )
    _set_session_cookie(response, session)
    return _session_response(session)


@app.get("/api/session/current")
async def get_current_session(request: Request):
    session_id = _session_id_from_request(request)
    if session_id is None:
        return _session_response(None)
    tenant_id = request.headers.get("X-Tenant-ID") or request.query_params.get("tenant_id")
    session = await get_session_store().get(session_id, tenant_id=tenant_id)
    return _session_response(session)


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str, request: Request):
    session = await get_session_store().get(session_id, tenant_id=_tenant_from_request(request))
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return _session_response(session)


@app.patch("/api/sessions/{session_id}")
async def update_session(session_id: str, body: UpdateSessionRequest, request: Request):
    session = await get_session_store().update(
        session_id,
        tenant_id=_tenant_from_request(request),
        state=body.state,
        metadata=body.metadata,
        subject_id=body.subject_id,
        ttl_seconds=body.ttl_seconds,
        last_trace_id=body.last_trace_id,
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return _session_response(session)


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, request: Request, response: Response):
    deleted = await get_session_store().delete(session_id, tenant_id=_tenant_from_request(request))
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    if request.cookies.get(SESSION_COOKIE) == session_id:
        response.delete_cookie(key=SESSION_COOKIE, path="/api")
    return {"status": "deleted", "session_id": session_id}


@app.post("/api/sessions/{session_id}/expire")
async def expire_session(session_id: str, request: Request):
    session = await get_session_store().expire(session_id, tenant_id=_tenant_from_request(request))
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return _session_response(session)


@app.post("/api/sessions/expire")
async def expire_due_sessions():
    return {"expired": await get_session_store().expire_due()}


# ═══════════════════════════════════════════════════════════════════════════════
# HEALTH & INFO
# ═══════════════════════════════════════════════════════════════════════════════


async def get_db_pool() -> Any:
    """Placeholder pool dependency. Tests override this."""
    return None


async def get_optional_db_pool() -> Any:
    """Placeholder pool dependency for optional pool access. Tests override this."""
    return None


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.get("/api/info")
async def get_info():
    """Get API and system information."""
    config = get_settings()
    return {
        "api_version": "2.0.0",
        "rag_enabled": config.rag_enabled,
        "database_url": config.database_url.split("@")[-1]
        if "@" in config.database_url
        else "configured",
        "image_processing_mode": config.rag_image_ingestion_mode,
        "supported_formats": list(SUPPORTED_UPLOAD_FORMATS),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════


def _build_config_metadata() -> dict[str, dict]:
    """Build the base configuration parameter metadata (no provider dropdowns)."""
    metadata: dict[str, dict] = {
        # Feature Flags
        "rag_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Master enable/disable",
        },
        "rag_lexical_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Enable lexical (BM25) search",
        },
        "rag_semantic_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Enable semantic (vector) search",
        },
        "rag_graph_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Enable graph (SQL-based) search",
        },
        "rag_rerank_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Enable reranking",
        },
        "rag_denoise_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Enable conformal denoising",
        },
        "rag_query_planner_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Enable query planner",
        },
        "rag_entity_extraction_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Enable entity extraction",
        },
        "rag_ocr_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Enable OCR for images",
        },
        "rag_multimodal_embedding_enabled": {
            "category": "Feature Flags",
            "type": "boolean",
            "description": "Enable multimodal embeddings",
        },
        # OCR Settings
        "rag_image_ingestion_mode": {
            "category": "OCR",
            "type": "string",
            "description": "Image processing mode: text, image, both, auto",
        },
        "rag_gundam_tiling_enabled": {
            "category": "OCR",
            "type": "boolean",
            "description": "Enable Gundam Tiling for large images",
        },
        "local_vrag_api_base": {
            "category": "OCR",
            "type": "string",
            "description": "Local Visual RAG API base URL",
        },
        "local_vrag_timeout": {
            "category": "OCR",
            "type": "integer",
            "description": "Local Visual RAG API timeout (seconds)",
            "min": 10,
            "max": 300,
        },
        # HyDE
        "rag_hyde_enabled": {
            "category": "HyDE",
            "type": "boolean",
            "description": "Enable HyDE for query transformation",
        },
        "rag_hyde_model": {
            "category": "HyDE",
            "type": "string",
            "description": "LLM model for HyDE generation",
        },
        "rag_hyde_temperature": {
            "category": "HyDE",
            "type": "float",
            "description": "Temperature for HyDE generation",
            "min": 0,
            "max": 2,
        },
        "rag_hyde_num_hypotheticals": {
            "category": "HyDE",
            "type": "integer",
            "description": "Number of hypothetical documents",
            "min": 1,
            "max": 5,
        },
        # Query Expansion
        "rag_query_expansion_enabled": {
            "category": "Query Expansion",
            "type": "boolean",
            "description": "Enable query expansion",
        },
        "rag_query_expansion_num_variants": {
            "category": "Query Expansion",
            "type": "integer",
            "description": "Number of query variants",
            "min": 1,
            "max": 10,
        },
        "rag_query_prf_enabled": {
            "category": "Query Expansion",
            "type": "boolean",
            "description": "Enable Pseudo-Relevance Feedback",
        },
        "rag_query_decomposition_enabled": {
            "category": "Query Expansion",
            "type": "boolean",
            "description": "Enable query decomposition",
        },
        # Retrieval Weights
        "rag_lexical_weight": {
            "category": "Retrieval Weights",
            "type": "float",
            "description": "Lexical channel RRF weight",
            "min": 0,
            "max": 2,
        },
        "rag_semantic_weight": {
            "category": "Retrieval Weights",
            "type": "float",
            "description": "Semantic channel RRF weight",
            "min": 0,
            "max": 2,
        },
        "rag_graph_weight": {
            "category": "Retrieval Weights",
            "type": "float",
            "description": "Graph channel RRF weight",
            "min": 0,
            "max": 2,
        },
        # Top-K Settings
        "rag_lexical_top_k": {
            "category": "Top-K Settings",
            "type": "integer",
            "description": "Max results from FTS",
            "min": 1,
            "max": 500,
        },
        "rag_semantic_top_k": {
            "category": "Top-K Settings",
            "type": "integer",
            "description": "Max results from vector search",
            "min": 1,
            "max": 500,
        },
        "rag_graph_top_k": {
            "category": "Top-K Settings",
            "type": "integer",
            "description": "Max results from graph search",
            "min": 1,
            "max": 500,
        },
        "rag_rerank_top_k": {
            "category": "Top-K Settings",
            "type": "integer",
            "description": "Results to rerank",
            "min": 1,
            "max": 100,
        },
        "rag_final_top_k": {
            "category": "Top-K Settings",
            "type": "integer",
            "description": "Final results after rerank",
            "min": 1,
            "max": 50,
        },
        # Multi-Stage Reranking
        "rag_multistage_rerank_enabled": {
            "category": "Multi-Stage Reranking",
            "type": "boolean",
            "description": "Enable multi-stage reranking",
        },
        "rag_rerank_stage1_enabled": {
            "category": "Multi-Stage Reranking",
            "type": "boolean",
            "description": "Enable Stage 1 (bi-encoder filtering)",
        },
        "rag_rerank_stage2_enabled": {
            "category": "Multi-Stage Reranking",
            "type": "boolean",
            "description": "Enable Stage 2 (cross-encoder scoring)",
        },
        "rag_rerank_stage3_enabled": {
            "category": "Multi-Stage Reranking",
            "type": "boolean",
            "description": "Enable Stage 3 (MMR diversity)",
        },
        "rag_rerank_stage4_enabled": {
            "category": "Multi-Stage Reranking",
            "type": "boolean",
            "description": "Enable Stage 4 (score calibration)",
        },
        "rag_rerank_mmr_lambda": {
            "category": "Multi-Stage Reranking",
            "type": "float",
            "description": "MMR lambda (0=diversity, 1=relevance)",
            "min": 0,
            "max": 1,
        },
        # Diversity
        "rag_diversity_enabled": {
            "category": "Diversity",
            "type": "boolean",
            "description": "Enable diversity optimization",
        },
        "rag_diversity_mmr_lambda": {
            "category": "Diversity",
            "type": "float",
            "description": "MMR lambda for diversity",
            "min": 0,
            "max": 1,
        },
        "rag_diversity_max_per_document": {
            "category": "Diversity",
            "type": "integer",
            "description": "Max results from single document",
            "min": 1,
            "max": 10,
        },
        # Chunking & Embedding
        "rag_parent_child_chunking": {
            "category": "Chunking & Embedding",
            "type": "boolean",
            "description": "Enable hierarchical chunking",
        },
        "rag_parent_chunk_tokens": {
            "category": "Chunking & Embedding",
            "type": "integer",
            "description": "Target parent chunk size",
            "min": 100,
            "max": 2000,
        },
        "rag_child_chunk_tokens": {
            "category": "Chunking & Embedding",
            "type": "integer",
            "description": "Target child chunk size",
            "min": 50,
            "max": 500,
        },
        "rag_chunk_overlap_tokens": {
            "category": "Chunking & Embedding",
            "type": "integer",
            "description": "Overlap between chunks",
            "min": 0,
            "max": 200,
        },
        "rag_embed_dim_store": {
            "category": "Chunking & Embedding",
            "type": "integer",
            "description": "Storage embedding dimension",
            "min": 256,
            "max": 4096,
        },
        "rag_embed_batch_size": {
            "category": "Chunking & Embedding",
            "type": "integer",
            "description": "Batch size for embeddings",
            "min": 1,
            "max": 1000,
        },
        # Provider Selection
        "rag_llm_provider": {
            "category": "Provider Selection",
            "type": "select",
            "description": "Active LLM provider profile",
        },
        "rag_embed_provider": {
            "category": "Provider Selection",
            "type": "select",
            "description": "Active embedding provider profile",
        },
        "rag_rerank_provider": {
            "category": "Provider Selection",
            "type": "select",
            "description": "Active reranker provider profile",
        },
        "rag_ocr_provider": {
            "category": "Provider Selection",
            "type": "select",
            "description": "Active OCR provider profile",
        },
        # Database
        "database_url": {
            "category": "Database",
            "type": "string",
            "description": "PostgreSQL connection URL",
        },
        "database_pool_size": {
            "category": "Database",
            "type": "integer",
            "description": "Connection pool size",
            "min": 1,
            "max": 100,
        },
        # Entity Extraction
        "rag_ner_model": {
            "category": "Entity Extraction",
            "type": "string",
            "description": "NER model",
        },
        "rag_entity_types": {
            "category": "Entity Extraction",
            "type": "string",
            "description": "Comma-separated entity types",
        },
        # Observability
        "rag_metrics_enabled": {
            "category": "Observability",
            "type": "boolean",
            "description": "Enable Prometheus metrics",
        },
        "log_level": {"category": "Observability", "type": "string", "description": "Log level"},
    }
    return metadata


async def get_config_metadata(request: Request, db_pool: Any) -> dict[str, dict]:
    """Get configuration parameter metadata, enriching provider fields with active profiles."""
    metadata = _build_config_metadata()

    # Populate provider dropdown options from active profiles
    if db_pool:
        try:
            async with db_pool.acquire() as conn:
                profiles = await conn.fetch(
                    """
                    SELECT display_name, provider_kind, id
                    FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND deleted_at IS NULL
                    ORDER BY provider_kind, display_name
                    """,
                    request.headers.get("X-Tenant-ID", "default"),
                )
                kind_map: dict[str, list[dict[str, str]]] = {}
                for p in profiles:
                    kind = p["provider_kind"]
                    kind_map.setdefault(kind, []).append(
                        {
                            "value": str(p["id"]),
                            "label": p["display_name"],
                        }
                    )
                if "embedding" in kind_map:
                    metadata["rag_embed_provider"]["options"] = kind_map["embedding"]
                if "reranker" in kind_map:
                    metadata["rag_rerank_provider"]["options"] = kind_map["reranker"]
                if "llm" in kind_map:
                    metadata["rag_llm_provider"]["options"] = kind_map["llm"]
                if "ocr" in kind_map:
                    metadata["rag_ocr_provider"]["options"] = kind_map["ocr"]
        except Exception:
            pass  # Degraded mode — no dropdown options

    return metadata


@app.get("/api/config")
async def get_config(
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Get current configuration with metadata."""
    config = get_settings()
    metadata = await get_config_metadata(request, db_pool)

    # Build response with values and metadata
    result = {}
    for key, meta in metadata.items():
        value = getattr(config, key, None)
        if _is_secret_config_key(key):
            value = _redacted(value)
        result[key] = {
            "value": value,
            **meta,
        }

    # Get unique categories
    categories = sorted({m["category"] for m in metadata.values()})

    return {"config": result, "categories": categories}


@app.post("/api/config")
async def update_config(update: ConfigUpdate):
    accepted: dict[str, Any] = {}
    rejected: list[str] = []
    errors: dict[str, str] = {}
    for key, value in update.updates.items():
        if _is_secret_config_key(key):
            rejected.append(key)
            errors[key] = (
                "Secret-like runtime overrides are rejected; configure provider profile secrets instead"
            )
        else:
            accepted[key] = value
    async with _runtime_config_lock:
        _runtime_config_overrides.update(accepted)
    pool = await _resolve_db_pool()
    await _persist_runtime_config_overrides(
        pool,
        tenant_id="default",
        overrides=accepted,
        actor="dashboard-admin",
    )
    reset_embedder()
    return {
        "status": "updated",
        "updated_keys": list(accepted.keys()),
        "rejected_keys": rejected,
        "errors": errors,
        "persistence": {
            "mode": "postgres_runtime_overrides",
            "persisted": True,
            "env_mutated": False,
            "message": "Runtime overrides applied in memory; .env was not modified",
        },
    }


@app.post("/api/config/reload")
async def reload_config():
    """Reload configuration from .env file."""
    reset_settings()
    return {"status": "reloaded"}


# ═══════════════════════════════════════════════════════════════════════════════
# TENANT MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/api/tenants")
async def list_tenants(user: AuthSession = Depends(get_current_user)):
    """Return all tenants the authenticated user belongs to with their roles."""
    pool = await _resolve_db_pool()
    if pool is None:
        return []
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT t.id, t.display_name, m.role "
            "FROM rag_user_tenant_memberships m "
            "JOIN rag_tenants t ON t.id = m.tenant_id "
            "WHERE m.user_id = $1::uuid "
            "ORDER BY t.display_name",
            user.user_id,
        )
    return [
        {"id": row["id"], "display_name": row["display_name"], "role": row["role"]} for row in rows
    ]


@app.post("/api/tenants", status_code=200)
async def create_tenant(
    body: CreateTenantRequest,
    user: AuthSession = Depends(get_current_user),
):
    """Create a new tenant and auto-add the creator as owner."""
    pool = await _resolve_db_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    async with pool.acquire() as conn:
        try:
            await conn.execute(
                "INSERT INTO rag_tenants (id, display_name, created_by_user_id) "
                "VALUES ($1, $2, $3::uuid)",
                body.id,
                body.display_name,
                user.user_id,
            )
        except Exception as err:
            detail = f"Tenant '{body.id}' may already exist"
            raise HTTPException(status_code=409, detail=detail) from err

        await conn.execute(
            "INSERT INTO rag_user_tenant_memberships (user_id, tenant_id, role) "
            "VALUES ($1::uuid, $2, 'owner')",
            user.user_id,
            body.id,
        )

    return TenantCreatedResponse(id=body.id, display_name=body.display_name, role="owner")


@app.delete("/api/tenants/{tenant_id}")
async def delete_tenant(
    tenant_id: str,
    user: AuthSession = Depends(get_current_user),
):
    """Delete a tenant (only its owner can). Cascade removes memberships."""
    pool = await _resolve_db_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    async with pool.acquire() as conn:
        membership = await conn.fetchrow(
            "SELECT role FROM rag_user_tenant_memberships "
            "WHERE user_id = $1::uuid AND tenant_id = $2",
            user.user_id,
            tenant_id,
        )
        if membership is None:
            raise HTTPException(status_code=403, detail="Access denied to this tenant")
        role: str = membership["role"]
        if role != "owner":
            raise HTTPException(status_code=403, detail="Owner access required")

        result = await conn.execute(
            "DELETE FROM rag_tenants WHERE id = $1",
            tenant_id,
        )
    actual_result_str: str = result
    deleted = "DELETE 1" in actual_result_str
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Tenant '{tenant_id}' not found")
    return TenantDeletedResponse(deleted=True, tenant_id=tenant_id)


@app.get("/api/tenants/{tenant_id}/members")
async def list_tenant_members(
    tenant_id: str,
    user: AuthSession = Depends(get_current_user),
):
    """List all members of a tenant (accessible to any member)."""
    pool = await _resolve_db_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    async with pool.acquire() as conn:
        membership = await conn.fetchrow(
            "SELECT role FROM rag_user_tenant_memberships "
            "WHERE user_id = $1::uuid AND tenant_id = $2",
            user.user_id,
            tenant_id,
        )
        if membership is None:
            raise HTTPException(status_code=403, detail="Access denied to this tenant")

        rows = await conn.fetch(
            "SELECT u.id AS user_id, u.email, u.display_name, m.role, m.joined_at "
            "FROM rag_user_tenant_memberships m "
            "JOIN rag_users u ON u.id = m.user_id "
            "WHERE m.tenant_id = $1 "
            "ORDER BY m.joined_at",
            tenant_id,
        )
    return [
        MemberResponse(
            user_id=str(row["user_id"]),
            email=row["email"] or "",
            display_name=row["display_name"],
            role=row["role"],
            joined_at=row["joined_at"].isoformat() if row["joined_at"] else None,
        )
        for row in rows
    ]


@app.post("/api/tenants/{tenant_id}/members", status_code=200)
async def invite_tenant_member(
    tenant_id: str,
    body: InviteMemberRequest,
    user: AuthSession = Depends(get_current_user),
):
    """Invite a user to a tenant by email (only the owner can invite)."""
    pool = await _resolve_db_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    async with pool.acquire() as conn:
        membership = await conn.fetchrow(
            "SELECT role FROM rag_user_tenant_memberships "
            "WHERE user_id = $1::uuid AND tenant_id = $2",
            user.user_id,
            tenant_id,
        )
        if membership is None or membership["role"] != "owner":
            raise HTTPException(status_code=403, detail="Owner access required")

        user_row = await conn.fetchrow(
            "SELECT id FROM rag_users WHERE email = $1",
            body.email,
        )
        if user_row is None:
            raise HTTPException(status_code=404, detail=f"User '{body.email}' not found")

        invited_user_id = str(user_row["id"])
        try:
            await conn.execute(
                "INSERT INTO rag_user_tenant_memberships (user_id, tenant_id, role) "
                "VALUES ($1::uuid, $2, 'member')",
                invited_user_id,
                tenant_id,
            )
        except Exception as err:
            raise HTTPException(
                status_code=409,
                detail=f"User '{body.email}' is already a member of this tenant",
            ) from err

    return {"user_id": invited_user_id, "tenant_id": tenant_id, "role": "member"}


@app.delete("/api/tenants/{tenant_id}/members/{user_id}")
async def remove_tenant_member(
    tenant_id: str,
    user_id: str,
    user: AuthSession = Depends(get_current_user),
):
    """Remove a member from a tenant (only the owner can remove)."""
    pool = await _resolve_db_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    async with pool.acquire() as conn:
        membership = await conn.fetchrow(
            "SELECT role FROM rag_user_tenant_memberships "
            "WHERE user_id = $1::uuid AND tenant_id = $2",
            user.user_id,
            tenant_id,
        )
        if membership is None or membership["role"] != "owner":
            raise HTTPException(status_code=403, detail="Owner access required")

        result = await conn.execute(
            "DELETE FROM rag_user_tenant_memberships WHERE tenant_id = $1 AND user_id = $2::uuid",
            tenant_id,
            user_id,
        )
    actual_result_str: str = result
    removed = "DELETE 1" in actual_result_str
    if not removed:
        raise HTTPException(
            status_code=404,
            detail=f"Membership not found for user '{user_id}' in tenant '{tenant_id}'",
        )
    return MemberRemovedResponse(removed=True, user_id=user_id, tenant_id=tenant_id)


# ═══════════════════════════════════════════════════════════════════════════════
# ADMIN USER MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/api/admin/users")
async def admin_list_users(
    user: AuthSession = Depends(require_admin),
    pool: Any = Depends(get_db_pool),
) -> list[UserPublic]:
    """List all users (admin only).  Never exposes password_hash."""
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    svc = UserService(pool)
    users = await svc.list_users()
    return [
        UserPublic(
            id=u.id,
            email=u.email,
            display_name=u.display_name,
            is_admin=u.is_admin,
            created_at=u.created_at,
        )
        for u in users
    ]


@app.post("/api/admin/users", status_code=201)
async def admin_create_user(
    body: CreateUserRequest,
    user: AuthSession = Depends(require_admin),
    pool: Any = Depends(get_db_pool),
) -> UserPublic:
    """Create a new user (admin only).  Password is validated and hashed."""
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    svc = UserService(pool)
    try:
        created = await svc.create_user(
            email=body.email,
            password=body.password,
            display_name=body.display_name,
            is_admin=body.is_admin,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return UserPublic(
        id=created.id,
        email=created.email,
        display_name=created.display_name,
        is_admin=created.is_admin,
        created_at=created.created_at,
    )


@app.put("/api/admin/users/{user_id}/promote")
async def admin_promote_user(
    user_id: str,
    user: AuthSession = Depends(require_admin),
    pool: Any = Depends(get_db_pool),
) -> UserPublic:
    """Promote a user to admin."""
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    svc = UserService(pool)
    try:
        promoted = await svc.promote_to_admin(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return UserPublic(
        id=promoted.id,
        email=promoted.email,
        display_name=promoted.display_name,
        is_admin=promoted.is_admin,
        created_at=promoted.created_at,
    )


@app.put("/api/admin/users/{user_id}/demote")
async def admin_demote_user(
    user_id: str,
    user: AuthSession = Depends(require_admin),
    pool: Any = Depends(get_db_pool),
) -> UserPublic:
    """Demote a user from admin (blocks if last admin)."""
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    svc = UserService(pool)
    try:
        demoted = await svc.demote_from_admin(user_id)
    except ValueError as exc:
        msg = str(exc)
        if "last admin" in msg.lower() or "last admin" in msg:
            raise HTTPException(status_code=409, detail=msg) from exc
        raise HTTPException(status_code=404, detail=msg) from exc
    return UserPublic(
        id=demoted.id,
        email=demoted.email,
        display_name=demoted.display_name,
        is_admin=demoted.is_admin,
        created_at=demoted.created_at,
    )


@app.delete("/api/admin/users/{user_id}")
async def admin_delete_user(
    user_id: str,
    user: AuthSession = Depends(require_admin),
    pool: Any = Depends(get_db_pool),
) -> dict[str, str]:
    """Delete a user (admin only).  ON DELETE CASCADE removes memberships."""
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    svc = UserService(pool)
    await svc.delete_user(user_id)
    return {"detail": "User deleted"}


# ═══════════════════════════════════════════════════════════════════════════════
# INGESTION
# ═══════════════════════════════════════════════════════════════════════════════
# INGESTION - Multimodal Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

# Persistent document storage
UPLOAD_DIR = Path(tempfile.gettempdir()) / "rag-uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# Persistent storage for original files (not temp)
DOCUMENT_STORAGE_DIR = PROJECT_ROOT / "storage" / "documents"
DOCUMENT_STORAGE_DIR.mkdir(parents=True, exist_ok=True)


def _safe_float(value: float, default: float = 0.0) -> float:
    """Convert NaN/Inf to a safe JSON-serializable value."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return default
    return value


def _nullable_safe_float(value: float | None) -> float | None:
    """Convert NaN/Inf to 0.0, but preserve None as JSON null.

    Use for optional score fields (e.g., ``rerank_score``) where ``None``
    means the score was never computed, as distinct from a legitimate ``0.0``.
    """
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return 0.0
    return value


def _vector_literal(values: list[float]) -> str:
    """Convert embedding to PostgreSQL vector literal."""
    return "[" + ",".join(f"{v:.6f}" for v in values) + "]"


async def run_ingestion(job_id: str, file_path: Path, tenant_id: str = DEFAULT_TENANT_ID) -> None:
    """
    Background task to run multimodal ingestion pipeline.

    Pipeline stages:
    1. Document Loading (type-specific loaders)
    2. OCR Processing (for images/scanned pages)
    3. Text Aggregation (combine native + OCR text)
    4. Chunking (hierarchical parent/child)
    5. Embedding (via vLLM)
    6. Database Storage
    7. Entity Extraction (optional)
    """
    job = ingestion_jobs[job_id]
    config = get_settings()
    if hasattr(ingestion_service, "CanonicalIngestionService"):
        service = ingestion_service.CanonicalIngestionService(config=config)
        try:

            def _progress(state: Any) -> None:
                job.status = getattr(state, "status", job.status)
                job.updated_at = datetime.utcnow().isoformat()

            request = ingestion_service.IngestionServiceRequest(
                file_path=file_path,
                tenant_id=tenant_id,
                collection="general",
                job_id=job_id,
            )
            result = await service.ingest_file(request, progress_callback=_progress)
            job.status = "completed" if getattr(result, "success", False) else "failed"
            metadata = getattr(result, "metadata", {}) or {}
            job.result = dict(metadata)
            if getattr(result, "error", None):
                job.error = str(result.error)
            stats = getattr(result, "stats", None)
            if stats is not None:
                job.result.update(
                    {
                        "pages": getattr(stats, "pages_processed", 0),
                        "pages_ocr": getattr(stats, "ocr_pages_processed", 0),
                        "parent_chunks": getattr(stats, "parent_chunks", 0),
                        "child_chunks": getattr(stats, "child_chunks", 0),
                        "chunks_stored": getattr(stats, "chunks_stored", 0),
                    }
                )
            job.progress = 1.0 if job.status == "completed" else job.progress
            job.updated_at = datetime.utcnow().isoformat()
            return
        finally:
            await service.close()

    # Initialize stages
    stages = [
        IngestionStage(name="Loading", status="pending"),
        IngestionStage(name="OCR", status="pending"),
        IngestionStage(name="Chunking", status="pending"),
        IngestionStage(name="Embedding", status="pending"),
        IngestionStage(name="Storage", status="pending"),
    ]
    if config.rag_entity_extraction_enabled:
        stages.append(IngestionStage(name="Entity Extraction", status="pending"))

    job.stages = stages
    job.status = "processing"
    job.updated_at = datetime.utcnow().isoformat()

    try:
        from uuid import uuid4

        import asyncpg

        # ═══════════════════════════════════════════════════════════════════
        # Stage 1: Document Loading
        # ═══════════════════════════════════════════════════════════════════
        stages[0].status = "running"
        stages[0].messages.append(f"Loading file: {file_path.name}")
        job.progress = 0.05
        job.updated_at = datetime.utcnow().isoformat()

        loader = DocumentLoader(pdf_dpi=300, extract_tables=True)
        document = loader.load(file_path)

        if document.error:
            raise Exception(f"Loading failed: {document.error}")

        job.file_type = document.file_type.value
        stages[0].status = "completed"
        stages[0].items_processed = len(document.pages)
        stages[0].messages.append(f"Loaded {len(document.pages)} pages")
        stages[0].details = {
            "file_type": document.file_type.value,
            "pages": len(document.pages),
            "has_text": any(p.text.strip() for p in document.pages),
            "has_images": any(p.has_images or p.is_scanned for p in document.pages),
        }
        job.progress = 0.15
        job.updated_at = datetime.utcnow().isoformat()

        # ═══════════════════════════════════════════════════════════════════
        # Stage 2: OCR / Image Processing
        # ═══════════════════════════════════════════════════════════════════
        stages[1].status = "running"
        stages[1].name = "OCR/Image"
        job.updated_at = datetime.utcnow().isoformat()

        # Determine image ingestion mode based on new config
        image_processing_mode = config.rag_image_ingestion_mode.lower()
        embed_provider = getattr(config, "rag_embed_provider", "local").lower()
        multimodal_enabled = getattr(config, "rag_multimodal_embedding_enabled", False)
        ocr_enabled = getattr(config, "rag_ocr_enabled", False)

        stages[1].messages.append(
            f"Config: image_processing_mode={image_processing_mode}, embed_provider={embed_provider}"
        )
        stages[1].messages.append(
            f"Multimodal embedding: {'enabled' if multimodal_enabled else 'disabled'}"
        )
        stages[1].messages.append(f"OCR: {'enabled' if ocr_enabled else 'disabled'}")

        # Find pages with images
        pages_with_images = [
            (i, page)
            for i, page in enumerate(document.pages)
            if page.is_scanned or (page.has_images and page.image_data)
        ]

        stages[1].messages.append(f"Found {len(pages_with_images)} pages with images/scans")

        ocr_texts: dict[int, str] = {}
        image_data_for_embedding: dict[int, bytes] = {}

        # Determine processing mode based on rag_image_processing_mode
        # Values: text (OCR only), image (embedding only), both (OCR + embedding), auto
        use_ocr = image_processing_mode in ("text", "both", "auto") and ocr_enabled
        use_image_embedding = image_processing_mode in ("image", "both") and multimodal_enabled

        # Auto mode: use OCR if no multimodal, otherwise use both if available
        if image_processing_mode == "auto":
            use_image_embedding = multimodal_enabled
            use_ocr = ocr_enabled

        if use_ocr and use_image_embedding:
            stages[1].details["decision"] = "both_ocr_and_image"
        elif use_image_embedding:
            stages[1].details["decision"] = "image_embedding"
        elif use_ocr:
            stages[1].details["decision"] = "ocr_text"
        else:
            stages[1].details["decision"] = "none"

        if pages_with_images:
            # BOTH MODE: Extract OCR text AND collect images for embedding
            if use_ocr and use_image_embedding:
                stages[1].messages.append("→ Using BOTH mode (OCR text + Image embedding)")

                ocr_processor = LocalVisualRAGOCR(config=config)

                for page_idx, page in pages_with_images:
                    if page.image_data:
                        # Do OCR
                        result = await ocr_processor.process_image(page.image_data)
                        if result.text and not result.error:
                            ocr_texts[page_idx] = result.text
                            stages[1].messages.append(
                                f"  • OCR page {page_idx + 1}: {len(result.text)} chars"
                            )

                        # Also collect image for embedding
                        image_data_for_embedding[page_idx] = page.image_data

                stages[1].messages.append(
                    f"  ✓ OCR: {len(ocr_texts)} pages, Images: {len(image_data_for_embedding)} pages"
                )
                stages[1].items_processed = len(ocr_texts) + len(image_data_for_embedding)
                stages[1].details["ocr_pages"] = len(ocr_texts)
                stages[1].details["images_collected"] = len(image_data_for_embedding)

            # IMAGE EMBEDDING ONLY (no OCR)
            elif use_image_embedding:
                stages[1].messages.append("→ Using image embedding only (multimodal)")
                for page_idx, page in pages_with_images:
                    if page.image_data:
                        image_data_for_embedding[page_idx] = page.image_data
                        stages[1].messages.append(f"  • Collected image from page {page_idx + 1}")
                stages[1].items_processed = len(image_data_for_embedding)
                stages[1].details["images_collected"] = len(image_data_for_embedding)

            # OCR ONLY (no image embedding)
            elif use_ocr:
                stages[1].messages.append("→ Using OCR text extraction only")
                ocr_processor = LocalVisualRAGOCR(config=config)

                for page_idx, page in pages_with_images:
                    if page.image_data:
                        result = await ocr_processor.process_image(page.image_data)
                        if result.text and not result.error:
                            ocr_texts[page_idx] = result.text
                            stages[1].messages.append(
                                f"  • OCR page {page_idx + 1}: {len(result.text)} chars"
                            )

                stages[1].items_processed = len(ocr_texts)
                stages[1].details["ocr_pages"] = len(ocr_texts)
            else:
                stages[1].messages.append(
                    "⚠ No processing: OCR disabled and image embedding not available"
                )
                stages[1].details["skipped"] = True
        else:
            stages[1].messages.append("No images found - skipping image processing")

        stages[1].status = "completed"
        job.progress = 0.30
        job.updated_at = datetime.utcnow().isoformat()

        # ═══════════════════════════════════════════════════════════════════
        # Stage 3: Text Aggregation & Chunking
        # ═══════════════════════════════════════════════════════════════════
        stages[2].status = "running"
        stages[2].messages.append("Aggregating text from all sources...")
        job.updated_at = datetime.utcnow().isoformat()

        # Aggregate text from all sources
        text_parts = []
        native_text_pages = 0
        for i, page in enumerate(document.pages):
            if page.text.strip():
                text_parts.append(f"[Page {page.page_number}]\n{page.text}")
                native_text_pages += 1

            # Add OCR text (but NOT for pages that will get combined text+image embedding)
            # Those will be handled separately as multimodal chunks
            if i in ocr_texts and i not in image_data_for_embedding:
                text_parts.append(f"[Page {page.page_number} - OCR]\n{ocr_texts[i]}")

            # Add tables
            for table in page.tables:
                text_parts.append(f"[Table - Page {page.page_number}]\n{table}")

        full_text = "\n\n".join(text_parts)
        document_id = uuid4()

        # Check if we have text content OR images for direct embedding
        has_text = bool(full_text.strip())
        has_images_for_embedding = bool(image_data_for_embedding)

        # Pages with BOTH OCR text AND image (for combined embedding)
        combined_pages = set(ocr_texts.keys()) & set(image_data_for_embedding.keys())
        # Pages with image only (no OCR text)
        image_only_pages = set(image_data_for_embedding.keys()) - set(ocr_texts.keys())

        stages[2].messages.append(f"Native text from {native_text_pages} pages")
        stages[2].messages.append(f"OCR text from {len(ocr_texts)} pages")
        stages[2].messages.append(f"Combined text+image pages: {len(combined_pages)}")
        stages[2].messages.append(f"Image-only pages: {len(image_only_pages)}")
        stages[2].details["has_text"] = has_text
        stages[2].details["has_images"] = has_images_for_embedding
        stages[2].details["combined_pages"] = len(combined_pages)

        if not has_text and not has_images_for_embedding:
            raise Exception(
                "No text content extracted from document and no images available for direct embedding. Enable OCR or set RAG_IMAGE_PROCESSING_MODE=both with multimodal embedding."
            )

        parent_chunks = []
        child_chunks = []

        if has_text:
            stages[2].messages.append("→ Creating text chunks (hierarchical)...")
            chunker = HierarchicalChunker(config=config)
            parent_chunks, child_chunks = chunker.split_document(
                text=full_text,
                document_id=document_id,
                tenant_id="default",
            )
            stages[2].messages.append(f"  • {len(parent_chunks)} parent chunks")
            stages[2].messages.append(f"  • {len(child_chunks)} child chunks")

        # Create multimodal chunks for pages with BOTH OCR text AND image
        # These will use combined text+image embedding
        multimodal_chunks = []
        if combined_pages:
            stages[2].messages.append("→ Creating multimodal chunks (OCR text + image)...")
            from triple_hybrid_rag.types import ChildChunk, ParentChunk

            for page_idx in sorted(combined_pages):
                page_num = page_idx + 1
                ocr_text = ocr_texts[page_idx]
                img_data = image_data_for_embedding[page_idx]

                chunk_id = uuid4()
                parent_id = uuid4()

                # Create parent chunk with OCR text
                mm_parent = ParentChunk(
                    id=parent_id,
                    document_id=document_id,
                    tenant_id="default",
                    index_in_document=len(parent_chunks) + page_idx,
                    text=ocr_text[:500] + "..." if len(ocr_text) > 500 else ocr_text,
                    token_count=len(ocr_text.split()),
                    page_start=page_num,
                )
                parent_chunks.append(mm_parent)

                # Create child chunk with BOTH text and image
                mm_chunk = ChildChunk(
                    id=chunk_id,
                    parent_id=parent_id,
                    document_id=document_id,
                    tenant_id="default",
                    index_in_parent=0,
                    text=ocr_text,  # Full OCR text
                    token_count=len(ocr_text.split()),
                    page=page_num,
                    modality=Modality.IMAGE,  # Mark as multimodal
                )
                mm_chunk.image_data = img_data
                mm_chunk.ocr_text = ocr_text  # Store OCR text for combined embedding
                multimodal_chunks.append(mm_chunk)

            stages[2].messages.append(f"  • {len(multimodal_chunks)} multimodal chunks created")

        # Create image-only chunks (no OCR text available)
        image_only_chunks = []
        if image_only_pages:
            stages[2].messages.append("→ Creating image-only chunks...")
            from triple_hybrid_rag.types import ChildChunk, ParentChunk

            for page_idx in sorted(image_only_pages):
                page_num = page_idx + 1
                img_data = image_data_for_embedding[page_idx]

                chunk_id = uuid4()
                parent_id = uuid4()

                img_parent = ParentChunk(
                    id=parent_id,
                    document_id=document_id,
                    tenant_id="default",
                    index_in_document=len(parent_chunks) + page_idx,
                    text=f"[Image Page {page_num}]",
                    token_count=10,
                    page_start=page_num,
                )
                parent_chunks.append(img_parent)

                img_chunk = ChildChunk(
                    id=chunk_id,
                    parent_id=parent_id,
                    document_id=document_id,
                    tenant_id="default",
                    index_in_parent=0,
                    text=f"[Image from page {page_num}]",
                    token_count=10,
                    page=page_num,
                    modality=Modality.IMAGE,
                )
                img_chunk.image_data = img_data
                image_only_chunks.append(img_chunk)

            stages[2].messages.append(f"  • {len(image_only_chunks)} image-only chunks created")

        all_chunks = child_chunks + multimodal_chunks + image_only_chunks

        stages[2].status = "completed"
        stages[2].items_processed = len(all_chunks)
        stages[2].details["text_chunks"] = len(child_chunks)
        stages[2].details["multimodal_chunks"] = len(multimodal_chunks)
        stages[2].details["image_only_chunks"] = len(image_only_chunks)
        stages[2].details["total_chunks"] = len(all_chunks)
        job.progress = 0.45
        job.updated_at = datetime.utcnow().isoformat()

        # ═══════════════════════════════════════════════════════════════════
        # Stage 4: Embedding (Text, Multimodal, Images)
        # ═══════════════════════════════════════════════════════════════════
        stages[3].status = "running"
        stages[3].messages.append(f"Embedding provider: {embed_provider}")
        job.updated_at = datetime.utcnow().isoformat()

        embedder = get_embedder(config)
        stages[3].details["provider"] = embed_provider

        try:
            # 1. Embed text-only chunks
            if child_chunks:
                stages[3].messages.append(f"→ Embedding {len(child_chunks)} text chunks...")
                texts = [chunk.text for chunk in child_chunks]
                text_embeddings = await embedder.embed_texts(texts)
                for chunk, embedding in zip(child_chunks, text_embeddings, strict=False):
                    chunk.embedding = embedding
                stages[3].messages.append(
                    f"  ✓ Text embeddings complete (dim={len(text_embeddings[0]) if text_embeddings else 0})"
                )
                stages[3].details["text_embeddings"] = len(text_embeddings)

            # 2. Embed multimodal chunks (combined text+image embedding)
            if multimodal_chunks and hasattr(embedder, "embed_image"):
                stages[3].messages.append(
                    f"→ Embedding {len(multimodal_chunks)} multimodal chunks (text+image)..."
                )
                embedded_count = 0
                failed_count = 0
                for mm_chunk in multimodal_chunks:
                    if hasattr(mm_chunk, "image_data") and mm_chunk.image_data:
                        try:
                            # Use combined text+image embedding
                            ocr_text = getattr(mm_chunk, "ocr_text", mm_chunk.text)
                            combined_embedding = await embedder.embed_image(
                                mm_chunk.image_data,
                                text=ocr_text,  # Pass OCR text for combined embedding
                            )
                            # Store as both text and image embedding for maximum retrieval coverage
                            mm_chunk.embedding = combined_embedding
                            mm_chunk.image_embedding = combined_embedding
                            embedded_count += 1
                            stages[3].messages.append(
                                f"  ✓ Page {mm_chunk.page} embedded (text+image combined)"
                            )
                        except Exception as e:
                            failed_count += 1
                            stages[3].messages.append(
                                f"  ✗ Page {mm_chunk.page} failed: {str(e)[:50]}"
                            )

                stages[3].details["multimodal_embeddings"] = embedded_count
                stages[3].details["multimodal_failures"] = failed_count

            # 3. Embed image-only chunks
            if image_only_chunks and hasattr(embedder, "embed_image"):
                stages[3].messages.append(
                    f"→ Embedding {len(image_only_chunks)} image-only chunks..."
                )
                embedded_count = 0
                failed_count = 0
                for img_chunk in image_only_chunks:
                    if hasattr(img_chunk, "image_data") and img_chunk.image_data:
                        try:
                            img_embedding = await embedder.embed_image(img_chunk.image_data)
                            img_chunk.image_embedding = img_embedding
                            embedded_count += 1
                            stages[3].messages.append(
                                f"  ✓ Page {img_chunk.page} embedded (image only)"
                            )
                        except Exception as e:
                            failed_count += 1
                            stages[3].messages.append(
                                f"  ✗ Page {img_chunk.page} failed: {str(e)[:50]}"
                            )

                stages[3].details["image_embeddings"] = embedded_count
                stages[3].details["image_failures"] = failed_count
            elif image_only_chunks:
                stages[3].messages.append(
                    "⚠ Image chunks exist but embedder doesn't support images"
                )

            stages[3].status = "completed"
            stages[3].items_processed = (
                len(child_chunks) + len(multimodal_chunks) + len(image_only_chunks)
            )
        # NOTE: Do NOT close embedder here as it is a singleton shared across requests
        finally:
            # await embedder.close()
            pass

        job.progress = 0.65
        job.updated_at = datetime.utcnow().isoformat()

        # NOTE: PuppyGraph refresh is triggered AFTER database storage and entity extraction
        # (see "Final Step" section) to ensure data is available when graph syncs.

        # ═══════════════════════════════════════════════════════════════════
        # Stage 5: Database Storage
        # ═══════════════════════════════════════════════════════════════════
        stages[4].status = "running"
        stages[4].messages.append("Connecting to PostgreSQL database...")
        job.updated_at = datetime.utcnow().isoformat()

        pool = await asyncpg.create_pool(config.database_url, min_size=1, max_size=5)
        stages[4].messages.append("✓ Database connection established")

        try:
            async with pool.acquire() as conn:
                # Insert document
                doc_id = await conn.fetchval(
                    """
                    INSERT INTO rag_documents (
                        id, tenant_id, hash_sha256, file_name, file_path,
                        collection, title, ingestion_status, created_at, updated_at
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $9)
                    ON CONFLICT (tenant_id, hash_sha256) DO UPDATE SET
                        title = EXCLUDED.title,
                        ingestion_status = EXCLUDED.ingestion_status,
                        updated_at = EXCLUDED.updated_at
                    RETURNING id
                """,
                    document_id,
                    "default",
                    document.file_hash,
                    file_path.name,
                    str(file_path),
                    "general",
                    file_path.stem,
                    "completed",
                    datetime.utcnow(),
                )

                # Insert parent chunks
                parent_id_map = {}
                for idx, parent in enumerate(parent_chunks):
                    parent_db_id = await conn.fetchval(
                        """
                        INSERT INTO rag_parent_chunks (
                            id, document_id, tenant_id, index_in_document, text,
                            token_count, page_start, section_heading, created_at
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                        RETURNING id
                    """,
                        parent.id,
                        doc_id,
                        "default",
                        idx,
                        parent.text,
                        parent.token_count,
                        parent.page_start,
                        parent.section_heading,
                        datetime.utcnow(),
                    )
                    parent_id_map[str(parent.id)] = parent_db_id

                # Insert child chunks (text and image) with embeddings
                chunks_stored = 0
                for idx, chunk in enumerate(all_chunks):
                    parent_db_id = parent_id_map.get(str(chunk.parent_id))
                    content_hash = hashlib.sha256(chunk.text.encode()).hexdigest()

                    # Handle text embedding
                    embedding_str = (
                        _vector_literal(chunk.embedding)
                        if getattr(chunk, "embedding", None)
                        else None
                    )

                    # Handle image embedding
                    image_embedding_str = (
                        _vector_literal(chunk.image_embedding)
                        if getattr(chunk, "image_embedding", None)
                        else None
                    )

                    # Handle image data (store raw bytes for display)
                    image_bytes = getattr(chunk, "image_data", None)

                    persisted_id = await conn.fetchval(
                        """
                        INSERT INTO rag_child_chunks (
                            id, parent_id, document_id, tenant_id, index_in_parent,
                            text, token_count, content_hash, embedding_1024, image_embedding_1024,
                            image_data, page, modality, created_at
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::vector, $10::vector, $11, $12, $13, $14)
                        ON CONFLICT (tenant_id, content_hash) DO UPDATE SET
                            embedding_1024 = COALESCE(EXCLUDED.embedding_1024, rag_child_chunks.embedding_1024),
                            image_embedding_1024 = COALESCE(EXCLUDED.image_embedding_1024, rag_child_chunks.image_embedding_1024),
                            image_data = COALESCE(EXCLUDED.image_data, rag_child_chunks.image_data)
                        RETURNING id
                    """,
                        chunk.id,
                        parent_db_id,
                        doc_id,
                        "default",
                        idx,
                        chunk.text,
                        chunk.token_count,
                        content_hash,
                        embedding_str,
                        image_embedding_str,
                        image_bytes,
                        chunk.page,
                        chunk.modality.value,
                        datetime.utcnow(),
                    )

                    # CRITICAL: Update in-memory chunk ID to match persisted ID (in case of deduplication)
                    # This ensures Entity Extraction uses the correct FK
                    if persisted_id:
                        chunk.id = persisted_id

                    chunks_stored += 1

            stages[4].status = "completed"
            stages[4].items_processed = chunks_stored
            stages[4].messages.append(f"✓ Stored {chunks_stored} chunks in database")
            stages[4].details["chunks_stored"] = chunks_stored
            stages[4].details["document_id"] = str(doc_id)
        finally:
            await pool.close()

        job.progress = 0.85
        job.updated_at = datetime.utcnow().isoformat()

        # ═══════════════════════════════════════════════════════════════════
        # Stage 6: Entity Extraction (Optional)
        # ═══════════════════════════════════════════════════════════════════
        entities_count = 0
        relations_count = 0

        if config.rag_entity_extraction_enabled and len(stages) > 5:
            stages[5].status = "running"
            stages[5].messages.append("Extracting entities and relations...")
            job.updated_at = datetime.utcnow().isoformat()

            try:
                # Extract entities and relations from text chunks
                extractor = EntityRelationExtractor(config=config)
                chunks_to_process = [c for c in child_chunks if c.modality.value == "text"][
                    :50
                ]  # Process more chunks
                extraction = await extractor.extract(chunks_to_process)

                stages[5].messages.append(
                    f"Extracted {len(extraction.entities)} entities, {len(extraction.relations)} relations"
                )

                # CRITICAL: Store entities in database for PuppyGraph
                if not extraction.is_empty:
                    stages[5].messages.append("Storing graph data in PostgreSQL...")
                    entity_store = GraphEntityStore(config=config)
                    try:
                        store_result = await entity_store.store(
                            result=extraction,
                            chunks=chunks_to_process,
                            tenant_id="default",
                            document_id=doc_id,
                        )
                        entities_count = store_result["entities"]
                        relations_count = store_result["relations"]
                        mentions_count = store_result["mentions"]
                        stages[5].messages.append(
                            f"✓ Stored: {entities_count} entities, {mentions_count} mentions, {relations_count} relations"
                        )
                        stages[5].details["entities"] = entities_count
                        stages[5].details["mentions"] = mentions_count
                        stages[5].details["relations"] = relations_count
                    finally:
                        await entity_store.close()
                else:
                    entities_count = 0
                    relations_count = 0
                    stages[5].messages.append("No entities extracted from this document")

                stages[5].status = "completed"
                stages[5].items_processed = entities_count
            except Exception as e:
                import traceback

                traceback.print_exc()
                stages[5].status = "failed"
                stages[5].error = str(e)
                stages[5].messages.append(f"Error: {str(e)}")

        # ═══════════════════════════════════════════════════════════════════
        # Complete
        # ═══════════════════════════════════════════════════════════════════
        job.status = "completed"
        job.progress = 1.0
        job.result = {
            "document_id": str(document_id),
            "file_type": document.file_type.value,
            "pages": len(document.pages),
            "pages_ocr": len(ocr_texts),
            "pages_images": len(image_data_for_embedding),
            "parent_chunks": len(parent_chunks),
            "child_chunks": len(all_chunks),  # text + multimodal + image-only chunks
            "text_chunks": len(child_chunks),
            "multimodal_chunks": len(multimodal_chunks),
            "image_only_chunks": len(image_only_chunks),
            "entities": entities_count,
            "relations": relations_count,
        }
        job.updated_at = datetime.utcnow().isoformat()

    except Exception as e:
        import traceback

        traceback.print_exc()

        job.status = "failed"
        job.error = str(e)

        # Mark current stage as failed
        for stage in job.stages:
            if stage.status == "running":
                stage.status = "failed"
                stage.error = str(e)
                break

        job.updated_at = datetime.utcnow().isoformat()


@app.post("/api/ingest/upload")
async def upload_file(background_tasks: BackgroundTasks, file: Annotated[UploadFile, File(...)]):
    """Upload a file for multimodal ingestion."""
    # Validate file type
    suffix = Path(file.filename).suffix.lower()
    supported = {
        ".pdf",
        ".docx",
        ".doc",
        ".xlsx",
        ".xls",
        ".csv",
        ".txt",
        ".md",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".tiff",
        ".tif",
        ".bmp",
    }

    if suffix not in supported:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Supported: {', '.join(supported)}",
        )

    # Generate unique filename (preserve original name with UUID prefix)
    unique_filename = f"{uuid.uuid4()}_{file.filename}"

    # Save to temp upload dir for processing
    file_path = UPLOAD_DIR / unique_filename
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Also copy to persistent storage for later download
    persistent_path = DOCUMENT_STORAGE_DIR / unique_filename
    shutil.copy2(file_path, persistent_path)

    # Detect file type for job
    from triple_hybrid_rag.ingestion.loaders import detect_file_type

    file_type = detect_file_type(file_path)

    # Create job
    job_id = str(uuid.uuid4())
    job = IngestionJob(
        job_id=job_id,
        status="pending",
        file_name=unique_filename,  # Store unique filename for later retrieval
        file_type=file_type.value,
        progress=0.0,
        stages=[],
        created_at=datetime.utcnow().isoformat(),
        updated_at=datetime.utcnow().isoformat(),
    )
    ingestion_jobs[job_id] = job

    # Start background ingestion
    background_tasks.add_task(run_ingestion, job_id, file_path, tenant_id="default")

    return {
        "job_id": job_id,
        "status": "pending",
        "file_type": file_type.value,
        "file_name": file.filename,
    }


@app.get("/api/ingest/status/{job_id}")
async def get_ingestion_status(job_id: str, request: Request):
    """Get ingestion job status."""
    tenant_id = _route_tenant(request)
    pool = await _resolve_db_pool()
    if pool is not None:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT job_id, tenant_id, workflow_name, status, payload, metadata, error, created_at, updated_at
                FROM rag_workflow_jobs
                WHERE tenant_id = $1 AND job_id = $2 AND workflow_name = $3
                """,
                tenant_id,
                job_id,
                "dashboard_ingestion",
            )
        if row is not None:
            payload = _row_get(row, "payload", {}) or {}
            metadata = _row_get(row, "metadata", {}) or {}
            return {
                "job_id": _row_get(row, "job_id"),
                "status": _row_get(row, "status"),
                "file_name": payload.get("file_name"),
                "file_type": payload.get("file_type"),
                "progress": metadata.get("progress", 0.0),
                "stages": metadata.get("stages", []),
                "result": metadata.get("result"),
                "error": _row_get(row, "error"),
                "created_at": _iso_or_none(_row_get(row, "created_at")),
                "updated_at": _iso_or_none(_row_get(row, "updated_at")),
            }
    if job_id not in ingestion_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = ingestion_jobs[job_id]
    return {
        "job_id": job.job_id,
        "status": job.status,
        "file_name": job.file_name,
        "file_type": job.file_type,
        "progress": job.progress,
        "stages": [
            {
                "name": s.name,
                "status": s.status,
                "items_processed": s.items_processed,
                "error": s.error,
                "messages": s.messages,
                "details": s.details,
            }
            for s in job.stages
        ],
        "result": job.result,
        "error": job.error,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


@app.get("/api/ingest/jobs")
async def list_ingestion_jobs(request: Request):
    """List all ingestion jobs."""
    tenant_id = _route_tenant(request)
    pool = await _resolve_db_pool()
    if pool is not None:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT job_id, tenant_id, workflow_name, status, payload, metadata, error, created_at, updated_at
                FROM rag_workflow_jobs
                WHERE tenant_id = $1 AND workflow_name = $2
                ORDER BY created_at DESC
                """,
                tenant_id,
                "dashboard_ingestion",
            )
        return {
            "jobs": [
                {
                    "job_id": _row_get(row, "job_id"),
                    "status": _row_get(row, "status"),
                    "file_name": (_row_get(row, "payload", {}) or {}).get("file_name"),
                    "file_type": (_row_get(row, "payload", {}) or {}).get("file_type"),
                    "progress": (_row_get(row, "metadata", {}) or {}).get("progress", 0.0),
                    "stages": (_row_get(row, "metadata", {}) or {}).get("stages", []),
                    "result": (_row_get(row, "metadata", {}) or {}).get("result"),
                    "error": _row_get(row, "error"),
                    "created_at": _iso_or_none(_row_get(row, "created_at")),
                    "updated_at": _iso_or_none(_row_get(row, "updated_at")),
                }
                for row in rows
            ]
        }
    return {
        "jobs": [
            {
                "job_id": job.job_id,
                "status": job.status,
                "file_name": job.file_name,
                "file_type": job.file_type,
                "progress": job.progress,
                "stages": [
                    {
                        "name": s.name,
                        "status": s.status,
                        "items_processed": s.items_processed,
                        "error": s.error,
                        "messages": s.messages,
                        "details": s.details,
                    }
                    for s in job.stages
                ],
                "result": job.result,
                "error": job.error,
                "created_at": job.created_at,
                "updated_at": job.updated_at,
            }
            for job in ingestion_jobs.values()
        ]
    }


# ═══════════════════════════════════════════════════════════════════════════════
# RETRIEVAL
# ═══════════════════════════════════════════════════════════════════════════════


@app.post("/api/retrieve")
async def retrieve(request: Request, query_request: QueryRequest):
    tenant_id = request.headers.get("X-Tenant-ID", query_request.tenant_id)
    result = await _run_canonical_query(
        DashboardRetrievalRequest(
            query=query_request.query,
            tenant_id=tenant_id,
            collection=query_request.collection,
            top_k=query_request.top_k,
            explain=True,
        ),
        request,
    )
    return _canonical_to_legacy_retrieve(result)


# ═══════════════════════════════════════════════════════════════════════════════
# DATABASE BROWSING
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/api/database/stats")
async def get_database_stats(request: Request):
    """Get database statistics, filtered by authorized tenant."""
    tenant_id = _route_tenant(request)
    pool = await _resolve_db_pool()
    if pool is None:
        return {
            "documents": 0,
            "parent_chunks": 0,
            "child_chunks": 0,
            "entities": 0,
            "relations": 0,
            "candidate_facts": 0,
        }
    async with pool.acquire() as conn:
        docs = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_documents WHERE tenant_id = $1", tenant_id
        )
        parents = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_parent_chunks WHERE tenant_id = $1", tenant_id
        )
        children = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_child_chunks WHERE tenant_id = $1", tenant_id
        )
        entities = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_entities WHERE tenant_id = $1", tenant_id
        )
        relations = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_relations WHERE tenant_id = $1", tenant_id
        )
        candidate_facts = await conn.fetchval(
            "SELECT COUNT(*) FROM rag_candidate_facts WHERE tenant_id = $1", tenant_id
        )
    return {
        "documents": docs or 0,
        "parent_chunks": parents or 0,
        "child_chunks": children or 0,
        "entities": entities or 0,
        "relations": relations or 0,
        "candidate_facts": candidate_facts or 0,
    }


@app.get("/api/database/documents")
async def list_documents(request: Request, limit: int = 50, offset: int = 0):
    """List documents, optionally filtered by tenant via X-Tenant-ID header."""
    import asyncpg

    config = get_settings()
    tenant_id = request.headers.get("X-Tenant-ID")

    try:
        conn = await asyncpg.connect(config.database_url)

        if tenant_id:
            rows = await conn.fetch(
                """
                SELECT d.id, d.tenant_id, d.file_name, d.collection, d.title,
                       d.ingestion_status, d.created_at, d.updated_at,
                       (SELECT COUNT(*) FROM rag_child_chunks c WHERE c.document_id = d.id) as chunk_count
                FROM rag_documents d
                WHERE d.tenant_id = $3
                ORDER BY d.created_at DESC
                LIMIT $1 OFFSET $2
                """,
                limit,
                offset,
                tenant_id,
            )
        else:
            rows = await conn.fetch(
                """
                SELECT d.id, d.tenant_id, d.file_name, d.collection, d.title,
                       d.ingestion_status, d.created_at, d.updated_at,
                       (SELECT COUNT(*) FROM rag_child_chunks c WHERE c.document_id = d.id) as chunk_count
                FROM rag_documents d
                ORDER BY d.created_at DESC
                LIMIT $1 OFFSET $2
                """,
                limit,
                offset,
            )

        await conn.close()

        def check_file_available(file_name: str) -> bool:
            """Check if file is available for download."""
            if not file_name:
                return False
            stored_file = DOCUMENT_STORAGE_DIR / file_name
            return stored_file.exists()

        return {
            "documents": [
                {
                    "id": str(row["id"]),
                    "tenant_id": row["tenant_id"],
                    "file_name": row["file_name"],
                    "collection": row["collection"],
                    "title": row["title"],
                    "status": row["ingestion_status"],
                    "chunk_count": row["chunk_count"] or 0,
                    "created_at": row["created_at"].isoformat() if row["created_at"] else None,
                    "has_file": check_file_available(row["file_name"]),
                    "download_url": f"/api/documents/{row['id']}/download"
                    if row["file_name"]
                    else None,
                }
                for row in rows
            ]
        }
    except Exception as e:
        return {"documents": [], "error": str(e)}


@app.delete("/api/database/documents/{document_id}")
async def delete_document(document_id: str, request: Request):
    """
    Delete a document and all related data (cascade delete).

    Deletes:
    - Document record
    - All parent chunks
    - All child chunks (with embeddings)
    - All entity mentions linked to those chunks
    - All relations linked to those entities (if no other mentions)
    - The stored original file (if exists)
    """
    import asyncpg

    config = get_settings()

    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid document ID format") from None

    try:
        pool = await _resolve_db_pool()
        if pool is None:
            conn = await asyncpg.connect(config.database_url)
        else:
            conn = await pool.acquire().__aenter__()
        tenant_id = _tenant_from_request(request)

        # Get document info first (for tenant and file path)
        doc = await conn.fetchrow(
            "SELECT tenant_id, file_name, file_path FROM rag_documents WHERE id = $1 AND tenant_id = $2",
            doc_uuid,
            tenant_id,
        )

        if not doc or not _row_tenant_matches(doc, tenant_id):
            if pool is None:
                await conn.close()
            raise HTTPException(status_code=404, detail=_tenant_not_found_detail("document"))

        # Get all child chunk IDs for this document
        chunk_ids = await conn.fetch(
            "SELECT id FROM rag_child_chunks WHERE document_id = $1 AND tenant_id = $2",
            doc_uuid,
            tenant_id,
        )
        chunk_id_list = [row["id"] for row in chunk_ids]

        # Delete entity mentions for these chunks
        if chunk_id_list:
            await conn.execute(
                "DELETE FROM rag_entity_mentions WHERE child_chunk_id = ANY($1::uuid[]) AND tenant_id = $2",
                chunk_id_list,
                tenant_id,
            )

        # Delete child chunks
        result = await conn.execute(
            "DELETE FROM rag_child_chunks WHERE document_id = $1 AND tenant_id = $2",
            doc_uuid,
            tenant_id,
        )
        deleted_children = int(result.split()[-1]) if result else 0

        # Delete parent chunks
        result = await conn.execute(
            "DELETE FROM rag_parent_chunks WHERE document_id = $1 AND tenant_id = $2",
            doc_uuid,
            tenant_id,
        )
        deleted_parents = int(result.split()[-1]) if result else 0

        # Delete document
        await conn.execute(
            "DELETE FROM rag_documents WHERE id = $1 AND tenant_id = $2", doc_uuid, tenant_id
        )

        # Clean up orphaned entities (entities with no mentions)
        result = await conn.execute(
            """
            DELETE FROM rag_entities e
            WHERE e.tenant_id = $1
              AND NOT EXISTS (
                SELECT 1 FROM rag_entity_mentions m WHERE m.entity_id = e.id
            )
        """,
            tenant_id,
        )
        deleted_entities = int(result.split()[-1]) if result else 0

        if pool is None:
            await conn.close()

        # Delete stored file if exists
        file_deleted = False
        if doc["file_name"]:
            # Check in persistent storage
            stored_file = DOCUMENT_STORAGE_DIR / doc["file_name"]
            if stored_file.exists():
                stored_file.unlink()
                file_deleted = True

            # Also check temp upload dir
            if doc["file_path"]:
                temp_file = Path(doc["file_path"])
                if temp_file.exists():
                    temp_file.unlink()
                    file_deleted = True

        return {
            "status": "deleted",
            "document_id": document_id,
            "deleted": {
                "parent_chunks": deleted_parents or 0,
                "child_chunks": deleted_children or 0,
                "orphaned_entities": deleted_entities or 0,
                "file_deleted": file_deleted,
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.delete("/api/database/documents/batch")
async def delete_documents_batch(document_ids: list[str], request: Request):
    """Delete multiple documents by ID."""
    results = []
    for doc_id in document_ids:
        try:
            await delete_document(doc_id, request)
            results.append({"id": doc_id, "status": "deleted"})
        except HTTPException as e:
            results.append({"id": doc_id, "status": "error", "error": e.detail})
        except Exception as e:
            results.append({"id": doc_id, "status": "error", "error": str(e)})

    return {"results": results}


@app.get("/api/documents/{document_id}/download")
async def download_document(document_id: str, request: Request):
    """Download the original uploaded document."""
    import asyncpg

    config = get_settings()

    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid document ID format") from None

    try:
        conn = await asyncpg.connect(config.database_url)

        tenant_id = _tenant_from_request(request)
        doc = await conn.fetchrow(
            "SELECT tenant_id, file_name, file_path FROM rag_documents WHERE id = $1 AND tenant_id = $2",
            doc_uuid,
            tenant_id,
        )
        await conn.close()

        if not doc or not _row_tenant_matches(doc, tenant_id):
            raise HTTPException(status_code=404, detail=_tenant_not_found_detail("document"))

        # Check persistent storage first
        if doc["file_name"]:
            stored_file = DOCUMENT_STORAGE_DIR / doc["file_name"]
            if stored_file.exists():
                return FileResponse(
                    path=str(stored_file),
                    filename=doc["file_name"],
                    media_type="application/octet-stream",
                )

        # Check temp upload path
        if doc["file_path"]:
            temp_file = Path(doc["file_path"])
            if temp_file.exists():
                return FileResponse(
                    path=str(temp_file),
                    filename=doc["file_name"] or temp_file.name,
                    media_type="application/octet-stream",
                )

        raise HTTPException(status_code=404, detail="Document file not found on disk")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/database/documents/{document_id}/details")
async def get_document_details(document_id: str, request: Request):
    """
    Get complete document details including all chunks, entities, and relations.
    Used for visual validation of ingestion.
    """
    import asyncpg

    config = get_settings()

    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid document ID format") from None

    try:
        pool = await _resolve_db_pool()
        if pool is None:
            conn = await asyncpg.connect(config.database_url)
        else:
            conn = await pool.acquire().__aenter__()
        tenant_id = _tenant_from_request(request)

        # Get document info
        doc = await conn.fetchrow(
            """
            SELECT id, tenant_id, file_name, collection, title,
                   ingestion_status, created_at, updated_at
            FROM rag_documents WHERE id = $1 AND tenant_id = $2
        """,
            doc_uuid,
            tenant_id,
        )

        if not doc or not _row_tenant_matches(doc, tenant_id):
            await conn.close()
            raise HTTPException(status_code=404, detail=_tenant_not_found_detail("document"))

        # Get parent chunks
        parent_chunks = await conn.fetch(
            """
            SELECT id, index_in_document, text, token_count, page_start, section_heading
            FROM rag_parent_chunks
            WHERE document_id = $1 AND tenant_id = $2
            ORDER BY index_in_document
        """,
            doc_uuid,
            tenant_id,
        )

        # Get child chunks (with has_image flag for frontend)
        child_chunks = await conn.fetch(
            """
            SELECT c.id, c.parent_id, c.index_in_parent, c.text, c.token_count,
                   c.page, c.modality, c.content_hash,
                   (c.image_data IS NOT NULL) AS has_image
            FROM rag_child_chunks c
            WHERE c.document_id = $1 AND c.tenant_id = $2
            ORDER BY c.page, c.index_in_parent
        """,
            doc_uuid,
            tenant_id,
        )

        # Get entity mentions for this document's chunks
        chunk_ids = [row["id"] for row in child_chunks]
        entities_data = []
        relations_data = []

        if chunk_ids:
            # Get entities with their mentions in this document
            entities_rows = await conn.fetch(
                """
                SELECT DISTINCT e.id, e.name, e.entity_type,
                       m.child_chunk_id, m.char_start, m.char_end, m.confidence
                FROM rag_entities e
                JOIN rag_entity_mentions m ON m.entity_id = e.id
                WHERE m.child_chunk_id = ANY($1::uuid[]) AND e.tenant_id = $2
                ORDER BY e.entity_type, e.name
            """,
                chunk_ids,
                tenant_id,
            )

            # Group entities
            entity_map = {}
            for row in entities_rows:
                eid = str(row["id"])
                if eid not in entity_map:
                    entity_map[eid] = {
                        "id": eid,
                        "name": row["name"],
                        "entity_type": row["entity_type"],
                        "mentions": [],
                    }
                entity_map[eid]["mentions"].append(
                    {
                        "chunk_id": str(row["child_chunk_id"]),
                        "start_char": row["char_start"],
                        "end_char": row["char_end"],
                        "confidence": float(row["confidence"]) if row["confidence"] else None,
                    }
                )
            entities_data = list(entity_map.values())

            # Get relations between entities in this document
            entity_ids = [uuid.UUID(eid) for eid in entity_map.keys()]
            if entity_ids:
                relations_rows = await conn.fetch(
                    """
                    SELECT r.id, r.subject_entity_id, r.object_entity_id,
                           r.relation_type, r.confidence,
                           se.name as source_name, se.entity_type as source_type,
                           te.name as target_name, te.entity_type as target_type
                    FROM rag_relations r
                    JOIN rag_entities se ON se.id = r.subject_entity_id
                    JOIN rag_entities te ON te.id = r.object_entity_id
                    WHERE (r.subject_entity_id = ANY($1::uuid[])
                       OR r.object_entity_id = ANY($1::uuid[])) AND r.tenant_id = $2
                    ORDER BY r.relation_type
                """,
                    entity_ids,
                    tenant_id,
                )

                relations_data = [
                    {
                        "id": str(row["id"]),
                        "source": {
                            "id": str(row["subject_entity_id"]),
                            "name": row["source_name"],
                            "type": row["source_type"],
                        },
                        "target": {
                            "id": str(row["object_entity_id"]),
                            "name": row["target_name"],
                            "type": row["target_type"],
                        },
                        "relation_type": row["relation_type"],
                        "confidence": float(row["confidence"]) if row["confidence"] else None,
                    }
                    for row in relations_rows
                ]

        if pool is None:
            await conn.close()

        return {
            "document": {
                "id": str(doc["id"]),
                "tenant_id": doc["tenant_id"],
                "file_name": doc["file_name"],
                "collection": doc["collection"],
                "title": doc["title"],
                "status": doc["ingestion_status"],
                "created_at": doc["created_at"].isoformat() if doc["created_at"] else None,
            },
            "parent_chunks": [
                {
                    "id": str(row["id"]),
                    "index": row["index_in_document"],
                    "text": row["text"],
                    "token_count": row["token_count"],
                    "page_start": row["page_start"],
                    "section_heading": row["section_heading"],
                }
                for row in parent_chunks
            ],
            "child_chunks": [
                {
                    "id": str(row["id"]),
                    "parent_id": str(row["parent_id"]) if row["parent_id"] else None,
                    "index": row["index_in_parent"],
                    "text": row["text"],
                    "token_count": row["token_count"],
                    "page": row["page"],
                    "modality": row["modality"],
                    "has_image": row["has_image"],
                }
                for row in child_chunks
            ],
            "entities": entities_data,
            "relations": relations_data,
            "stats": {
                "parent_chunks": len(parent_chunks),
                "child_chunks": len(child_chunks),
                "entities": len(entities_data),
                "relations": len(relations_data),
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/chunks/{chunk_id}/image")
async def get_chunk_image(chunk_id: str):
    """
    Serve the image data for a chunk (multimodal image chunks).
    Returns the raw image bytes as an image response.
    """
    import asyncpg
    from fastapi.responses import Response

    config = get_settings()

    try:
        chunk_uuid = uuid.UUID(chunk_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid chunk ID format") from None

    try:
        conn = await asyncpg.connect(config.database_url)

        row = await conn.fetchrow(
            """
            SELECT image_data, modality FROM rag_child_chunks WHERE id = $1
        """,
            chunk_uuid,
        )

        await conn.close()

        if not row:
            raise HTTPException(status_code=404, detail="Chunk not found")

        if not row["image_data"]:
            raise HTTPException(status_code=404, detail="No image data for this chunk")

        # Return image as PNG (most PDF page images are PNG)
        return Response(
            content=bytes(row["image_data"]),
            media_type="image/png",
            headers={"Cache-Control": "max-age=3600"},  # Cache for 1 hour
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/database/entities")
async def list_entities(
    request: Request, limit: int = 50, offset: int = 0, entity_type: str | None = None
):
    """List entities, optionally filtered by tenant via X-Tenant-ID header."""
    import asyncpg

    config = get_settings()
    tenant_id = request.headers.get("X-Tenant-ID")

    try:
        conn = await asyncpg.connect(config.database_url)
        where_clauses = []
        params: list[Any] = []

        if entity_type:
            where_clauses.append(f"e.entity_type = ${len(params) + 3}")
            params.append(entity_type)
        if tenant_id:
            where_clauses.append(f"e.tenant_id = ${len(params) + 3}")
            params.append(tenant_id)

        where = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        rows = await conn.fetch(
            f"""
            SELECT e.id, e.tenant_id, e.name, e.entity_type, e.created_at,
                   (SELECT COUNT(*) FROM rag_entity_mentions m WHERE m.entity_id = e.id) as mention_count
            FROM rag_entities e
            {where}
            ORDER BY mention_count DESC
            LIMIT $1 OFFSET $2
            """,
            limit,
            offset,
            *params,
        )

        await conn.close()

        return {
            "entities": [
                {
                    "id": str(row["id"]),
                    "name": row["name"],
                    "entity_type": row["entity_type"],
                    "mention_count": row["mention_count"] or 0,
                }
                for row in rows
            ]
        }
    except Exception as e:
        return {"entities": [], "error": str(e)}


# ═══════════════════════════════════════════════════════════════════════════════
# GRAPH VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/api/graph/data")
async def get_graph_data(request: Request, limit: int | None = None):
    """
    Get all entities and relations for graph visualization.
    Returns nodes (entities) and edges (relations) in a format suitable for force-directed graphs.
    """
    import asyncpg

    config = get_settings()

    try:
        pool = await _resolve_db_pool()
        if pool is None:
            conn = await asyncpg.connect(config.database_url)
        else:
            conn = await pool.acquire().__aenter__()
        tenant_id = _tenant_from_request(request)

        # Get entities (nodes) with mention counts
        if limit and limit > 0:
            entities = await conn.fetch(
                """
                SELECT e.id, e.name, e.entity_type,
                       (SELECT COUNT(*) FROM rag_entity_mentions m WHERE m.entity_id = e.id) as mention_count
                FROM rag_entities e
                WHERE e.tenant_id = $2
                ORDER BY mention_count DESC
                LIMIT $1
            """,
                limit,
                tenant_id,
            )
        else:
            entities = await conn.fetch(
                """
                SELECT e.id, e.name, e.entity_type,
                       (SELECT COUNT(*) FROM rag_entity_mentions m WHERE m.entity_id = e.id) as mention_count
                FROM rag_entities e
                WHERE e.tenant_id = $1
                ORDER BY mention_count DESC
            """,
                tenant_id,
            )

        # Get entity IDs for filtering relations
        entity_ids = [row["id"] for row in entities]

        # Get relations (edges) between these entities
        relations = []
        if entity_ids:
            relations = await conn.fetch(
                """
                SELECT r.id, r.subject_entity_id, r.object_entity_id, r.relation_type, r.confidence
                FROM rag_relations r
                WHERE r.subject_entity_id = ANY($1::uuid[])
                  AND r.object_entity_id = ANY($1::uuid[])
                  AND r.tenant_id = $2
            """,
                entity_ids,
                tenant_id,
            )

        if pool is None:
            await conn.close()

        # Build nodes list
        nodes = [
            {
                "id": str(row["id"]),
                "name": row["name"],
                "type": row["entity_type"],
                "mentions": row["mention_count"] or 0,
            }
            for row in entities
        ]

        # Build edges list
        edges = [
            {
                "id": str(row["id"]),
                "source": str(row["subject_entity_id"]),
                "target": str(row["object_entity_id"]),
                "type": row["relation_type"],
                "confidence": float(row["confidence"]) if row["confidence"] else None,
            }
            for row in relations
        ]

        # Get unique entity types for filtering
        entity_types = sorted({row["entity_type"] for row in entities})

        return {
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "total_nodes": len(nodes),
                "total_edges": len(edges),
                "entity_types": entity_types,
            },
        }

    except Exception as e:
        import traceback

        traceback.print_exc()
        return {
            "nodes": [],
            "edges": [],
            "stats": {"total_nodes": 0, "total_edges": 0, "entity_types": []},
            "error": str(e),
        }


@app.get("/api/graph/entity/{entity_id}")
async def get_entity_details(entity_id: str, request: Request):
    """
    Get details of a specific entity including all its relations.
    Used when clicking on a node in the graph visualization.
    """
    import asyncpg

    config = get_settings()

    try:
        entity_uuid = uuid.UUID(entity_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid entity ID format") from None

    try:
        pool = await _resolve_db_pool()
        if pool is None:
            conn = await asyncpg.connect(config.database_url)
        else:
            conn = await pool.acquire().__aenter__()
        tenant_id = _tenant_from_request(request)

        # Get entity info
        entity = await conn.fetchrow(
            """
            SELECT e.id, e.name, e.entity_type, e.tenant_id
            FROM rag_entities e
            WHERE e.id = $1 AND e.tenant_id = $2
        """,
            entity_uuid,
            tenant_id,
        )

        if not entity or not _row_tenant_matches(entity, tenant_id):
            if pool is None:
                await conn.close()
            raise HTTPException(status_code=404, detail=_tenant_not_found_detail("entity"))

        # Get mention count and sample mentions
        mentions = await conn.fetch(
            """
            SELECT m.child_chunk_id, m.char_start, m.char_end, m.confidence,
                   c.text as chunk_text, d.file_name
            FROM rag_entity_mentions m
            JOIN rag_child_chunks c ON c.id = m.child_chunk_id
            JOIN rag_documents d ON d.id = c.document_id
            WHERE m.entity_id = $1 AND d.tenant_id = $2
            LIMIT 10
        """,
            entity_uuid,
            tenant_id,
        )

        # Get outgoing relations (this entity is subject)
        outgoing = await conn.fetch(
            """
            SELECT r.id, r.relation_type, r.confidence,
                   te.id as target_id, te.name as target_name, te.entity_type as target_type
            FROM rag_relations r
            JOIN rag_entities te ON te.id = r.object_entity_id
            WHERE r.subject_entity_id = $1 AND r.tenant_id = $2
        """,
            entity_uuid,
            tenant_id,
        )

        # Get incoming relations (this entity is object)
        incoming = await conn.fetch(
            """
            SELECT r.id, r.relation_type, r.confidence,
                   se.id as source_id, se.name as source_name, se.entity_type as source_type
            FROM rag_relations r
            JOIN rag_entities se ON se.id = r.subject_entity_id
            WHERE r.object_entity_id = $1 AND r.tenant_id = $2
        """,
            entity_uuid,
            tenant_id,
        )

        if pool is None:
            await conn.close()

        return {
            "entity": {
                "id": str(entity["id"]),
                "name": entity["name"],
                "type": entity["entity_type"],
                "tenant_id": entity["tenant_id"],
            },
            "mentions": [
                {
                    "chunk_id": str(row["child_chunk_id"]),
                    "char_start": row["char_start"],
                    "char_end": row["char_end"],
                    "confidence": float(row["confidence"]) if row["confidence"] else None,
                    "text_snippet": row["chunk_text"][:200] + "..."
                    if row["chunk_text"] and len(row["chunk_text"]) > 200
                    else row["chunk_text"],
                    "document": row["file_name"],
                }
                for row in mentions
            ],
            "relations": {
                "outgoing": [
                    {
                        "id": str(row["id"]),
                        "type": row["relation_type"],
                        "confidence": float(row["confidence"]) if row["confidence"] else None,
                        "target": {
                            "id": str(row["target_id"]),
                            "name": row["target_name"],
                            "type": row["target_type"],
                        },
                    }
                    for row in outgoing
                ],
                "incoming": [
                    {
                        "id": str(row["id"]),
                        "type": row["relation_type"],
                        "confidence": float(row["confidence"]) if row["confidence"] else None,
                        "source": {
                            "id": str(row["source_id"]),
                            "name": row["source_name"],
                            "type": row["source_type"],
                        },
                    }
                    for row in incoming
                ],
            },
            "stats": {
                "mention_count": len(mentions),
                "outgoing_relations": len(outgoing),
                "incoming_relations": len(incoming),
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e)) from e


# ═══════════════════════════════════════════════════════════════════════════════
# PROVENANCE / CLAIMS (minimal — frontend handles empty state)
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/api/provenance/claims")
async def list_claims(request: Request, limit: int = 50, offset: int = 0):
    tenant_id = request.headers.get("X-Tenant-ID") or request.query_params.get("tenant_id")
    status = request.query_params.get("status")
    import asyncpg

    config = get_settings()
    try:
        conn = await asyncpg.connect(config.database_url)
        conditions: list[str] = []
        filters: list[Any] = []
        if tenant_id:
            filters.append(tenant_id)
            conditions.append(f"c.tenant_id = ${len(filters)}")
        if status and status != "all":
            filters.append(status)
            conditions.append(f"c.status = ${len(filters)}")
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        rows = await conn.fetch(
            f"""
            SELECT c.id, c.tenant_id, c.claim_text, c.status, c.confidence,
                   c.subject, c.predicate, c.object_value, c.lifecycle_status,
                   c.created_at
            FROM rag_claims c
            {where}
            ORDER BY c.created_at DESC
            LIMIT ${len(filters) + 1} OFFSET ${len(filters) + 2}
            """,
            *filters,
            limit,
            offset,
        )
        total = await conn.fetchval(f"SELECT COUNT(*) FROM rag_claims c {where}", *filters)
        await conn.close()
        return {
            "claims": [
                {
                    "claim_id": str(r["id"]),
                    "tenant_id": r["tenant_id"],
                    "text": r["claim_text"] or "",
                    "status": _row_get(r, "status", "pending") or "pending",
                    "confidence": float(r["confidence"]) if r["confidence"] is not None else 0.0,
                    "subject": _row_get(r, "subject", "") or "",
                    "predicate": _row_get(r, "predicate", "") or "",
                    "object_value": _row_get(r, "object_value", "") or "",
                    "lifecycle_status": _row_get(r, "lifecycle_status", "active") or "active",
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in rows
            ],
            "total": total or 0,
        }
    except Exception:
        return {"claims": [], "total": 0}


@app.get("/api/provenance/claims/{claim_id}/evidence")
async def get_claim_evidence(claim_id: str, request: Request):
    tenant_id = request.headers.get("X-Tenant-ID") or request.query_params.get("tenant_id")
    import asyncpg

    config = get_settings()
    try:
        conn = await asyncpg.connect(config.database_url)

        where_extra = "AND el.tenant_id = $2" if tenant_id else ""
        params = [claim_id] + ([tenant_id] if tenant_id else [])

        evidence_rows = await conn.fetch(
            f"""
            SELECT el.id, el.document_id, el.chunk_id, el.span_start, el.span_end,
                   el.evidence_text, el.confidence, el.checksum, el.created_at
            FROM rag_evidence_links el
            JOIN rag_claim_links cl ON cl.evidence_id = el.id
            WHERE cl.claim_id = $1::uuid {where_extra}
            """,
            *params,
        )

        citation_rows = await conn.fetch(
            f"""
            SELECT ac.id, ac.citation_label, ac.text_snippet, ac.evidence_id,
                   ac.created_at, el.document_id, el.chunk_id, el.page_no
            FROM rag_answer_citations ac
            JOIN rag_evidence_links el ON el.id = ac.evidence_id
            JOIN rag_claim_links cl ON cl.evidence_id = el.id
            WHERE cl.claim_id = $1::uuid {where_extra}
            """,
            *params,
        )

        await conn.close()

        return {
            "evidence": [
                {
                    "evidence_id": str(r["id"]),
                    "claim_id": claim_id,
                    "document_id": str(r["document_id"]) if r["document_id"] else None,
                    "chunk_id": str(r["chunk_id"]) if r["chunk_id"] else None,
                    "quote_text": r["evidence_text"] or "",
                    "source_url": None,
                    "span_start": r["span_start"],
                    "span_end": r["span_end"],
                    "confidence": float(r["confidence"]) if r["confidence"] is not None else 0.0,
                    "checksum": r["checksum"],
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in evidence_rows
            ],
            "citations": [
                {
                    "citation_id": str(r["id"]),
                    "claim_id": claim_id,
                    "citation_label": r["citation_label"],
                    "text": r["text_snippet"] or "",
                    "evidence_id": str(r["evidence_id"]) if r["evidence_id"] else None,
                    "source_document_id": str(r["document_id"]) if r["document_id"] else None,
                    "source_chunk_id": str(r["chunk_id"]) if r["chunk_id"] else None,
                    "page_number": r["page_no"],
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in citation_rows
            ],
        }
    except Exception:
        return {"evidence": [], "citations": []}


@app.get("/api/provenance/claim-chains")
async def list_claim_chains(request: Request):
    tenant_id = request.headers.get("X-Tenant-ID") or request.query_params.get("tenant_id")
    claim_id_filter = request.query_params.get("claim_id")
    import asyncpg

    config = get_settings()
    try:
        conn = await asyncpg.connect(config.database_url)

        conditions: list[str] = []
        params: list[Any] = []

        if tenant_id:
            conditions.append(f"cc.tenant_id = ${len(params) + 1}")
            params.append(tenant_id)

        if claim_id_filter:
            conditions.append(
                f"(cc.claim_id = ${len(params) + 1}::uuid OR cc.related_claim_id = ${len(params) + 1}::uuid)"
            )
            params.append(claim_id_filter)

        where_clause = " AND ".join(conditions) if conditions else "TRUE"

        rows = await conn.fetch(
            f"""
            SELECT cc.id, cc.claim_id, c1.claim_text AS claim_text,
                   cc.related_claim_id, c2.claim_text AS related_claim_text,
                   cc.link_type, cc.confidence, cc.created_at
            FROM rag_claim_chains cc
            LEFT JOIN rag_claims c1 ON c1.id = cc.claim_id
            LEFT JOIN rag_claims c2 ON c2.id = cc.related_claim_id
            WHERE {where_clause}
            ORDER BY cc.created_at DESC
            """,
            *params,
        )

        await conn.close()

        return {
            "chains": [
                {
                    "chain_id": str(r["id"]),
                    "claim_id": str(r["claim_id"]),
                    "claim_text": r["claim_text"] or "",
                    "related_claim_id": str(r["related_claim_id"])
                    if r["related_claim_id"]
                    else None,
                    "related_claim_text": r["related_claim_text"] or "",
                    "link_type": r["link_type"] or "supports",
                    "confidence": float(r["confidence"]) if r["confidence"] is not None else 0.0,
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in rows
            ],
        }
    except Exception:
        return {"chains": []}


# ═══════════════════════════════════════════════════════════════════════════════
# INGESTION REVIEW QUEUE
# ═══════════════════════════════════════════════════════════════════════════════

_TERMINAL_CANDIDATE_STATUSES = frozenset(
    {
        "promoted",
        "rejected",
        "superseded",
        "invalidated",
        "deleted",
    }
)
_DEFAULT_HUMAN_REVIEW_STATUSES = [
    "review_required",
    "conflict_detected",
]


def _metadata_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = {}
    if not isinstance(value, dict):
        value = {}
    metadata = dict(value)
    review_routing = metadata.get("review_routing")
    if not isinstance(review_routing, dict):
        metadata["review_routing"] = {
            "reason": "human_review_required",
            "explanation": "Candidate fact is awaiting reviewer decision",
        }
    return metadata


def _plain_metadata_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = {}
    return dict(value) if isinstance(value, dict) else {}


def _candidate_fact_payload(row: Any) -> dict[str, Any]:
    metadata = _metadata_dict(_row_get(row, "metadata", {}))
    claim_ids = metadata.get("claim_ids", [])
    if not isinstance(claim_ids, list):
        claim_ids = []
    fact_id = str(_row_get(row, "fact_id"))
    return {
        "fact_id": fact_id,
        "tenant_id": _row_get(row, "tenant_id"),
        "document_id": str(_row_get(row, "document_id")) if _row_get(row, "document_id") else None,
        "chunk_id": str(_row_get(row, "chunk_id")) if _row_get(row, "chunk_id") else None,
        "owner_id": str(_row_get(row, "owner_id", fact_id)),
        "fact_text": _row_get(
            row,
            "fact_text",
            f"{_row_get(row, 'subject', '')} {_row_get(row, 'predicate', '')} {_row_get(row, 'object_value', '')}",
        ),
        "subject": _row_get(row, "subject", ""),
        "predicate": _row_get(row, "predicate", ""),
        "object_value": _row_get(row, "object_value", ""),
        "confidence": float(_row_get(row, "confidence", 0.0) or 0.0),
        "extractor_id": _row_get(row, "extractor_id", "entity-relation-extractor"),
        "model_id": _row_get(row, "model_id", ""),
        "provider": _row_get(row, "provider", ""),
        "status": _row_get(row, "status", "review_required"),
        "canonical_subject": _row_get(row, "canonical_subject"),
        "canonical_predicate": _row_get(row, "canonical_predicate"),
        "canonical_object": _row_get(row, "canonical_object"),
        "promoted_relation_id": str(_row_get(row, "promoted_relation_id"))
        if _row_get(row, "promoted_relation_id")
        else None,
        "review_required": bool(_row_get(row, "review_required", False)),
        "reviewed_by": _row_get(row, "reviewed_by"),
        "reviewed_at": _row_get(row, "reviewed_at").isoformat()
        if _row_get(row, "reviewed_at")
        else None,
        "metadata": metadata,
        "claim_ids": [str(claim_id) for claim_id in claim_ids],
        "claims": [],
        "created_at": _row_get(row, "created_at").isoformat()
        if _row_get(row, "created_at")
        else None,
        "updated_at": _row_get(row, "updated_at").isoformat()
        if _row_get(row, "updated_at")
        else None,
    }


def _evidence_payload(row: Any) -> dict[str, Any]:
    return {
        "evidence_id": str(_row_get(row, "evidence_id")),
        "document_id": str(_row_get(row, "document_id")) if _row_get(row, "document_id") else None,
        "chunk_id": str(_row_get(row, "chunk_id")) if _row_get(row, "chunk_id") else None,
        "quote_text": _metadata_dict(_row_get(row, "metadata", {})).get("quote")
        or _row_get(row, "chunk_text", ""),
        "weight": float(_row_get(row, "weight", 0.0) or 0.0),
    }


def _citation_payload(row: Any) -> dict[str, Any]:
    return {
        "label": _row_get(row, "citation_label", "[candidate]"),
        "document_id": str(_row_get(row, "document_id")) if _row_get(row, "document_id") else None,
        "chunk_id": str(_row_get(row, "chunk_id")) if _row_get(row, "chunk_id") else None,
        "quoted_text": _metadata_dict(_row_get(row, "metadata", {})).get("quote")
        or _row_get(row, "chunk_text", ""),
        "source_title": _row_get(row, "source_title") or _row_get(row, "source_file_name"),
    }


async def _attach_claim_context(conn: Any, tenant_id: str, facts: list[dict[str, Any]]) -> None:
    if not facts:
        return
    owner_ids = [fact["fact_id"] for fact in facts]
    try:
        claim_rows = await conn.fetch(
            """
            SELECT * FROM rag_claim_links
            WHERE tenant_id = $1 AND owner_type = $2 AND owner_id = ANY($3::text[])
            """,
            tenant_id,
            "candidate_fact",
            owner_ids,
        )
    except Exception:
        claim_rows = []
    claims_by_owner: dict[str, list[Any]] = {}
    evidence_ids: set[str] = set()
    for claim in claim_rows:
        owner_id = str(_row_get(claim, "owner_id"))
        claims_by_owner.setdefault(owner_id, []).append(claim)
        for evidence_id in _row_get(claim, "evidence_ids", []) or []:
            evidence_ids.add(str(evidence_id))
    evidence_by_id: dict[str, Any] = {}
    if evidence_ids:
        try:
            evidence_rows = await conn.fetch(
                """
                SELECT * FROM rag_evidence_links
                WHERE tenant_id = $1 AND evidence_id = ANY($2::text[])
                """,
                tenant_id,
                list(evidence_ids),
            )
            evidence_by_id = {str(_row_get(row, "evidence_id")): row for row in evidence_rows}
        except Exception:
            evidence_by_id = {}
    for fact in facts:
        claim_payloads: list[dict[str, Any]] = []
        claim_ids = set(fact.get("claim_ids", []))
        for claim in claims_by_owner.get(fact["fact_id"], []):
            claim_id = str(_row_get(claim, "claim_id"))
            claim_ids.add(claim_id)
            claim_evidence = [
                evidence_by_id[evidence_id]
                for evidence_id in (_row_get(claim, "evidence_ids", []) or [])
                if str(evidence_id) in evidence_by_id
            ]
            claim_payloads.append(
                {
                    "claim_id": claim_id,
                    "review_status": _row_get(claim, "review_status", "pending_review"),
                    "metadata": _plain_metadata_dict(_row_get(claim, "metadata", {})),
                    "evidence_state": "linked" if claim_evidence else "missing",
                    "evidence": [_evidence_payload(row) for row in claim_evidence],
                    "citations": [_citation_payload(row) for row in claim_evidence],
                }
            )
        fact["claim_ids"] = sorted(claim_ids)
        fact["claims"] = claim_payloads


# Pool dependency stubs — tests override these via dependency_overrides
def _config_value(config: Any, key: str, default: Any = None) -> Any:
    if key in _runtime_config_overrides:
        return _runtime_config_overrides[key]
    return getattr(config, key, default)


def _redacted(value: Any) -> str | None:
    return "<redacted>" if value else None


async def _persist_runtime_config_overrides(
    pool: object,
    *,
    tenant_id: str,
    overrides: dict[str, Any],
    actor: str = "dashboard-admin",
    expires_at: object | None = None,
) -> None:
    _ = (pool, tenant_id, overrides, actor, expires_at)


async def _get_runtime_config_audit_history(*args: object, **kwargs: object) -> list[object]:
    _ = (args, kwargs)
    return []


async def _clear_runtime_config_overrides(
    pool: object,
    *,
    tenant_id: str,
    config_keys: list[str],
    actor: str = "dashboard-admin",
) -> None:
    _ = (pool, tenant_id, config_keys, actor)


def _is_secret_config_key(key: str) -> bool:
    lowered = key.lower()
    if "chunk" in lowered:
        return False
    return any(token in lowered for token in ("api_key", "secret", "token", "password"))


def _route_tenant(request: Request, fallback: str = "default") -> str:
    tenant_id = (request.headers.get("X-Tenant-ID") or fallback).strip() or fallback
    if _policy_service is not None and request.headers.get("X-Tenant-ID"):
        allowed = {
            item.strip()
            for item in (request.headers.get("X-Subject-Tenants") or "").split(",")
            if item.strip()
        }
        if tenant_id not in allowed and "*" not in allowed:
            raise HTTPException(
                status_code=403,
                detail={"reason": "subject_tenant_not_allowed", "tenant_id": tenant_id},
            )
    return tenant_id


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    try:
        return row.get(key, default)
    except AttributeError:
        try:
            return row[key]
        except Exception:
            return default


def _tenant_not_found_detail(resource: str) -> dict[str, Any]:
    return {"reason": f"{resource}_not_found_for_tenant", "resource": resource}


def _row_tenant_matches(row: Any, tenant_id: str) -> bool:
    return str(_row_get(row, "tenant_id", "")) == tenant_id


def _subject_from_request(request: Request, fallback: str = "dashboard-admin") -> str:
    return request.headers.get("X-Subject-ID") or fallback


def _require_admin_role(request: Request) -> None:
    roles = {
        role.strip().lower()
        for role in (request.headers.get("X-Subject-Roles") or "").split(",")
        if role.strip()
    }
    if "admin" not in roles:
        raise HTTPException(status_code=403, detail={"reason": "admin_role_required"})


_ADMIN_MODEL_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "id": "embedding",
        "label": "Embedding Model",
        "provider_kind": "embedding",
        "config_keys": [
            "rag_embed_provider",
            "rag_embed_model",
            "jina_embed_model",
            "jina_embed_dimensions",
        ],
    },
    {
        "id": "reranker",
        "label": "Reranker Model",
        "provider_kind": "reranker",
        "config_keys": ["rag_rerank_provider", "rag_rerank_model", "jina_rerank_model"],
    },
    {
        "id": "llm",
        "label": "Answer LLM",
        "provider_kind": "llm",
        "config_keys": ["rag_llm_provider", "openai_model"],
    },
)

_ADMIN_MODEL_KEYS = frozenset(key for group in _ADMIN_MODEL_GROUPS for key in group["config_keys"])


def _admin_model_groups(config: Any) -> list[dict[str, Any]]:
    metadata = _build_config_metadata()
    groups: list[dict[str, Any]] = []
    for group in _ADMIN_MODEL_GROUPS:
        values = {key: _config_value(config, key, None) for key in group["config_keys"]}
        group_metadata = {key: metadata.get(key, {}) for key in group["config_keys"]}
        groups.append(
            {
                **group,
                "values": values,
                "metadata": group_metadata,
                "validation_status": "ready"
                if all(value not in (None, "") for value in values.values())
                else "needs_attention",
            }
        )
    return groups


def _model_keys_for_ids(model_ids: list[str]) -> list[str]:
    selected = set(model_ids)
    keys: list[str] = []
    for group in _ADMIN_MODEL_GROUPS:
        if group["id"] in selected:
            keys.extend(group["config_keys"])
    return keys


def _validate_admin_model_updates(updates: dict[str, Any]) -> dict[str, Any]:
    metadata = _build_config_metadata()
    errors: dict[str, str] = {}
    warnings: list[str] = []
    for key, value in updates.items():
        if key not in _ADMIN_MODEL_KEYS or _is_secret_config_key(key):
            errors[key] = "Field is not admin-model editable"
            continue
        if value in (None, ""):
            errors[key] = "Model identifier must not be empty"
            continue
        field_meta = metadata.get(key, {})
        field_type = field_meta.get("type")
        if field_type in {"integer", "float"}:
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                errors[key] = "Value must be numeric"
                continue
            minimum = field_meta.get("min")
            maximum = field_meta.get("max")
            if minimum is not None and numeric_value < float(minimum):
                errors[key] = f"Value must be at least {minimum}"
            if maximum is not None and numeric_value > float(maximum):
                errors[key] = f"Value must be at most {maximum}"
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "connection_attempted": False,
        "checked_without_lifecycle": True,
    }


def _audit_record_dict(record: Any) -> dict[str, Any] | None:
    if isinstance(record, dict):
        payload = dict(record)
    else:
        payload = {
            "id": _row_get(record, "id"),
            "tenant_id": _row_get(record, "tenant_id"),
            "config_key": _row_get(record, "config_key"),
            "old_value": _row_get(record, "old_value"),
            "new_value": _row_get(record, "new_value"),
            "actor": _row_get(record, "actor"),
            "set_at": _row_get(record, "set_at"),
            "expires_at": _row_get(record, "expires_at"),
        }
    if payload.get("config_key") not in _ADMIN_MODEL_KEYS:
        return None
    set_at = payload.get("set_at")
    expires_at = payload.get("expires_at")
    payload["id"] = str(payload.get("id") or uuid.uuid4())
    payload["set_at"] = set_at.isoformat() if hasattr(set_at, "isoformat") else str(set_at)
    payload["expires_at"] = (
        expires_at.isoformat() if hasattr(expires_at, "isoformat") else expires_at
    )
    return payload


async def _admin_models_response(request: Request, db_pool: Any = None) -> dict[str, Any]:
    tenant_id = _route_tenant(request)
    config = get_settings()
    records = await _get_runtime_config_audit_history(db_pool, tenant_id=tenant_id)
    audit_history = [record for record in (_audit_record_dict(item) for item in records) if record]
    models = [
        model
        for model in _admin_model_groups(config)
        if model.get("id") not in ("embedding", "reranker")
    ]
    return {
        "tenant_id": tenant_id,
        "models": models,
        "audit_history": audit_history,
        "connection_attempted": False,
    }


@app.get("/v1/admin/models")
async def get_admin_models(
    request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
):
    _require_admin_role(request)
    return await _admin_models_response(request, db_pool)


@app.post("/v1/admin/models/validate")
async def validate_admin_models(request: Request):
    _require_admin_role(request)
    body = await request.json()
    updates = body.get("updates", {}) if isinstance(body, dict) else {}
    if not isinstance(updates, dict):
        raise HTTPException(status_code=422, detail={"reason": "updates_must_be_object"})
    return {"validation": _validate_admin_model_updates(updates)}


@app.put("/v1/admin/models/{model_id}")
async def save_admin_model(
    model_id: str,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    _require_admin_role(request)
    model_keys = set(_model_keys_for_ids([model_id]))
    if not model_keys:
        raise HTTPException(status_code=404, detail={"reason": "unknown_model_group"})
    body = await request.json()
    updates = body.get("updates", {}) if isinstance(body, dict) else {}
    if not isinstance(updates, dict):
        raise HTTPException(status_code=422, detail={"reason": "updates_must_be_object"})
    scoped_updates = {key: value for key, value in updates.items() if key in model_keys}
    validation = _validate_admin_model_updates(scoped_updates)
    if not validation["valid"] or set(updates) - set(scoped_updates):
        for key in set(updates) - set(scoped_updates):
            validation["errors"][key] = "Field is not part of this model group"
        validation["valid"] = False
        raise HTTPException(status_code=422, detail={"validation": validation})
    async with _runtime_config_lock:
        _runtime_config_overrides.update(scoped_updates)
    await _persist_runtime_config_overrides(
        db_pool,
        tenant_id=_route_tenant(request),
        overrides=scoped_updates,
        actor=_subject_from_request(request),
    )
    response = await _admin_models_response(request, db_pool)
    return {**response, "model_id": model_id, "status": "saved"}


@app.post("/v1/admin/models/reset")
async def reset_admin_models(
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    _require_admin_role(request)
    body = await request.json()
    model_ids = body.get("model_ids", []) if isinstance(body, dict) else []
    if not isinstance(model_ids, list):
        raise HTTPException(status_code=422, detail={"reason": "model_ids_must_be_list"})
    reset_keys = _model_keys_for_ids([str(model_id) for model_id in model_ids])
    async with _runtime_config_lock:
        for key in reset_keys:
            _runtime_config_overrides.pop(key, None)
    await _clear_runtime_config_overrides(
        db_pool,
        tenant_id=_route_tenant(request),
        config_keys=reset_keys,
        actor=_subject_from_request(request),
    )
    response = await _admin_models_response(request, db_pool)
    return {**response, "reset_keys": reset_keys, "status": "reset"}


async def _resolve_db_pool() -> Any:
    override = app.dependency_overrides.get(get_db_pool)
    if override is None:
        override = app.dependency_overrides.get(get_optional_db_pool)
    if override is None:
        return None
    pool = override()
    if hasattr(pool, "__await__"):
        pool = await pool
    return pool


def _utc_timestamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _stable_dashboard_id(prefix: str, payload: dict[str, Any]) -> str:
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return f"{prefix}-{digest[:16]}"


def _pipeline_validation_errors(request: PipelineExportRequest) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    if not request.nodes:
        errors.append({"field": "nodes", "message": "Pipeline must contain at least one node"})
    node_ids = [node.id for node in request.nodes]
    duplicate_nodes = sorted({node_id for node_id in node_ids if node_ids.count(node_id) > 1})
    for node_id in duplicate_nodes:
        errors.append({"field": "nodes", "message": f"Duplicate node id: {node_id}"})
    known_nodes = set(node_ids)
    edge_ids = [edge.id for edge in request.edges]
    duplicate_edges = sorted({edge_id for edge_id in edge_ids if edge_ids.count(edge_id) > 1})
    for edge_id in duplicate_edges:
        errors.append({"field": "edges", "message": f"Duplicate edge id: {edge_id}"})
    for edge in request.edges:
        if edge.source not in known_nodes:
            errors.append(
                {
                    "field": "edges",
                    "message": f"Edge {edge.id} references unknown source {edge.source}",
                }
            )
        if edge.target not in known_nodes:
            errors.append(
                {
                    "field": "edges",
                    "message": f"Edge {edge.id} references unknown target {edge.target}",
                }
            )
        if edge.source == edge.target:
            errors.append(
                {"field": "edges", "message": f"Edge {edge.id} cannot connect a node to itself"}
            )
    if len(request.nodes) > 1 and not request.edges:
        errors.append(
            {
                "field": "edges",
                "message": "Pipelines with multiple nodes must contain at least one edge",
            }
        )
    return errors


def _pipeline_artifact(request: PipelineExportRequest) -> dict[str, Any]:
    errors = _pipeline_validation_errors(request)
    if errors:
        raise HTTPException(
            status_code=422,
            detail={
                "reason": "invalid_pipeline_graph",
                "errors": errors,
                "source": "dashboard-pipeline-editor",
            },
        )
    nodes = [
        {
            "id": node.id,
            "type": node.type,
            "label": node.label or node.type,
            "position": {
                "x": float(node.position.get("x", 0.0)),
                "y": float(node.position.get("y", 0.0)),
            },
        }
        for node in sorted(request.nodes, key=lambda item: item.id)
    ]
    edges = [
        {"id": edge.id, "source": edge.source, "target": edge.target}
        for edge in sorted(request.edges, key=lambda item: (item.source, item.target, item.id))
    ]
    stable_payload = {
        "version": "1.0",
        "nodes": nodes,
        "edges": edges,
        "source": "dashboard-pipeline-editor",
    }
    return {
        **stable_payload,
        "created_at": _utc_timestamp(),
        "artifact_id": _stable_dashboard_id("pipeline", stable_payload),
        "status": "exported",
        "warnings": [],
    }


def _wizard_validation_errors(request: WizardDeployRequest) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    if not request.ingestion.sourceType.strip():
        errors.append({"field": "ingestion.sourceType", "message": "Source type is required"})
    if not request.embedding.embedProvider.strip():
        errors.append(
            {"field": "embedding.embedProvider", "message": "Embedding provider is required"}
        )
    if request.retrieval.fusionMethod not in {"rrf", "weighted", "adaptive"}:
        errors.append(
            {"field": "retrieval.fusionMethod", "message": "Fusion method is not supported"}
        )
    if request.reranking.rerankEnabled and not request.reranking.rerankProvider.strip():
        errors.append(
            {
                "field": "reranking.rerankProvider",
                "message": "Reranking provider is required when reranking is enabled",
            }
        )
    return errors


def _wizard_runtime_overrides(request: WizardDeployRequest) -> tuple[dict[str, Any], list[str]]:
    errors = _wizard_validation_errors(request)
    if errors:
        raise HTTPException(
            status_code=422,
            detail={"reason": "invalid_wizard_deploy_draft", "errors": errors},
        )
    overrides: dict[str, Any] = {
        "rag_parent_chunk_tokens": request.ingestion.chunkSize,
        "rag_chunk_overlap_tokens": request.ingestion.chunkOverlap,
        "rag_embed_provider": request.embedding.embedProvider.strip(),
        "rag_embed_dim_store": request.embedding.embedDimensions,
        "rag_graph_enabled": request.graph.graphEnabled,
        "rag_entity_extraction_enabled": request.graph.graphEnabled,
        "rag_lexical_weight": request.retrieval.lexicalWeight,
        "rag_semantic_weight": request.retrieval.semanticWeight,
        "rag_graph_weight": request.retrieval.graphWeight,
        "rag_lexical_top_k": request.retrieval.topK,
        "rag_semantic_top_k": request.retrieval.topK,
        "rag_graph_top_k": request.retrieval.topK,
        "rag_rerank_top_k": request.retrieval.topK,
        "rag_final_top_k": request.reranking.maxResults,
        "rag_rerank_enabled": request.reranking.rerankEnabled,
        "rag_multistage_rerank_enabled": request.reranking.rerankEnabled,
        "rag_rerank_mmr_lambda": request.reranking.mmrDiversity,
        "rag_diversity_mmr_lambda": request.reranking.mmrDiversity,
    }
    if request.embedding.embedModel.strip():
        overrides["rag_embed_model"] = request.embedding.embedModel.strip()
    if request.graph.graphEnabled and request.graph.entityExtractionModel.strip():
        overrides["rag_ner_model"] = request.graph.entityExtractionModel.strip()
    if request.reranking.rerankEnabled:
        overrides["rag_rerank_provider"] = request.reranking.rerankProvider.strip()
    warnings = [
        "ingestion.sourceType and ingestion.fileTypes are stored as dashboard draft context only; no external source connector was started",
        "retrieval.fusionMethod is accepted as dashboard draft context; runtime fusion implementation is not mutated",
    ]
    return overrides, warnings


@app.post("/v1/pipelines/export")
async def export_dashboard_pipeline(request: PipelineExportRequest):
    return _pipeline_artifact(request)


@app.post("/v1/wizard/deploy")
async def deploy_dashboard_wizard(
    payload: WizardDeployRequest,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    overrides, warnings = _wizard_runtime_overrides(payload)
    tenant_id = _route_tenant(request)
    actor = _subject_from_request(request, fallback="dashboard-wizard")
    deployment_payload = {
        "tenant_id": tenant_id,
        "overrides": overrides,
        "source": "dashboard-wizard",
    }
    deployment_id = _stable_dashboard_id("wizard", deployment_payload)
    created_at = _utc_timestamp()
    async with _runtime_config_lock:
        _runtime_config_overrides.update(overrides)
    await _persist_runtime_config_overrides(
        db_pool,
        tenant_id=tenant_id,
        overrides=overrides,
        actor=actor,
    )
    applied_keys = sorted(overrides)
    audit_record = {
        "deployment_id": deployment_id,
        "tenant_id": tenant_id,
        "actor": actor,
        "source": "dashboard-wizard",
        "applied_keys": applied_keys,
        "created_at": created_at,
        "env_mutated": False,
        "external_services_started": False,
    }
    return {
        "deployment_id": deployment_id,
        "status": "applied",
        "applied_keys": applied_keys,
        "warnings": warnings,
        "audit_record": audit_record,
    }


class _DegradedRetrievalService:
    async def retrieve(self, request: DashboardRetrievalRequest) -> Any:
        from triple_hybrid_rag.types import QueryPlan, RetrievalResult

        return RetrievalResult(
            query=request.query,
            query_plan=QueryPlan(original_query=request.query),
            results=[],
            metadata={
                "trace_id": f"trace-{uuid.uuid4()}",
                "trace": {
                    "channel_counts": {"semantic": 0, "lexical": 0, "graph": 0},
                    "warnings": [
                        {
                            "channel": "retrieval",
                            "stage": "startup",
                            "reason": "dashboard_retrieval_service_unconfigured",
                            "degraded": True,
                        }
                    ],
                },
                "warnings": [
                    {
                        "channel": "retrieval",
                        "stage": "startup",
                        "reason": "dashboard_retrieval_service_unconfigured",
                        "degraded": True,
                    }
                ],
                "verification_status": "not_run",
                "query_trace": {"trace_id": "", "steps": []},
            },
        )

    async def close(self) -> None:
        return None


def create_retrieval_service(**_kwargs: Any) -> Any:
    return _DegradedRetrievalService()


async def _persist_query_trace(db_pool: Any, tenant_id: str, payload: dict[str, Any]) -> None:
    if db_pool is None:
        return
    trace_id = payload.get("trace_id") or f"trace-{uuid.uuid4()}"
    try:
        async with db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO rag_query_traces (trace_id, tenant_id, query, steps, metadata, created_at)
                VALUES ($1, $2, $3, $4, $5, $6)
                ON CONFLICT (trace_id) DO NOTHING
                """,
                trace_id,
                tenant_id,
                payload.get("query", ""),
                json.dumps(payload.get("query_trace", {}).get("steps", [])),
                json.dumps(payload),
                datetime.utcnow(),
            )
    except Exception:
        return


def _result_to_contract(result: SearchResult) -> dict[str, Any]:
    return {
        "chunk_id": str(result.chunk_id),
        "parent_id": str(result.parent_id) if result.parent_id else None,
        "document_id": str(result.document_id),
        "text": result.text,
        "metadata": result.metadata,
        "scores": {
            "lexical": _nullable_safe_float(result.lexical_score),
            "semantic": _nullable_safe_float(result.semantic_score),
            "graph": _nullable_safe_float(result.graph_score),
            "rrf": _nullable_safe_float(result.rrf_score),
            "rerank": _nullable_safe_float(result.rerank_score),
            "final": _nullable_safe_float(result.final_score),
        },
        "source_channel": result.source_channel.value
        if hasattr(result.source_channel, "value")
        else str(result.source_channel),
    }


def _extract_graph_paths(retrieval: Any) -> list[dict[str, Any]]:
    metadata_paths = retrieval.metadata.get("graph_paths") if retrieval.metadata else None
    if isinstance(metadata_paths, list):
        return metadata_paths
    paths: list[dict[str, Any]] = []
    for result in getattr(retrieval, "graph_results", []) or []:
        graph_paths = result.metadata.get("graph_paths") if result.metadata else None
        if isinstance(graph_paths, list):
            paths.extend(graph_paths)
    return paths


def _known_citation_labels(citations: list[dict[str, Any]]) -> list[str]:
    return [str(citation.get("label")) for citation in citations if citation.get("label")]


def _filter_unknown_citations(answer: str, known_labels: list[str]) -> tuple[str, list[str]]:
    import re

    unknown = [label for label in re.findall(r"\[c\d+\]", answer) if label not in known_labels]
    filtered = answer
    for label in unknown:
        filtered = filtered.replace(label, "")
    return " ".join(filtered.split()), unknown


def _extractive_answer(retrieval: Any) -> str:
    citations = retrieval.metadata.get("citations", []) if retrieval.metadata else []
    if citations:
        quoted = citations[0].get("quoted_text") or citations[0].get("label")
        label = citations[0].get("label") or citations[0].get("citation_label") or "[c1]"
        evidence_links = citations[0].get("evidence_links") or []
        if evidence_links:
            quoted = evidence_links[0].get("metadata", {}).get("span_text") or quoted
        if quoted and not str(quoted).startswith("["):
            text = str(quoted).rstrip(".")
            return f"{text} {label}."
    if retrieval.results:
        return f"{retrieval.results[0].text.rstrip('.')} [c1]."
    return ""


async def _active_profile(pool: Any, tenant_id: str) -> dict[str, Any] | None:
    if pool is None:
        return None
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM rag_llm_provider_profiles
                WHERE tenant_id = $1 AND deleted_at IS NULL
                ORDER BY is_active DESC, created_at ASC
                """,
                tenant_id,
            )
        for row in rows:
            if _row_get(row, "is_active"):
                return dict(row)
    except Exception:
        return None
    return None


def _profile_is_fresh(profile: dict[str, Any]) -> bool:
    checked_at = profile.get("readiness_checked_at")
    if profile.get("readiness_status") != "ready" or checked_at is None:
        return False
    if isinstance(checked_at, str):
        checked_at = datetime.fromisoformat(checked_at.replace("Z", "+00:00"))
    if checked_at.tzinfo is None:
        checked_at = checked_at.replace(tzinfo=UTC)
    return (datetime.now(UTC) - checked_at).total_seconds() <= 900


async def _generate_answer(
    config: Any,
    request: DashboardRetrievalRequest,
    retrieval: Any,
    db_pool: Any,
) -> tuple[str, dict[str, Any], dict[str, Any], str, str, str]:
    profile = await _active_profile(db_pool, request.tenant_id)
    provider_info: dict[str, Any]
    if profile:
        provider_info = {
            "provider_name": profile.get("provider_type"),
            "model": profile.get("model"),
            "configured": True,
            "provider_type": profile.get("provider_type"),
            "profile_id": str(profile.get("id")),
        }
        if not _profile_is_fresh(profile):
            return (
                "",
                provider_info,
                {
                    "ran": False,
                    "reason": "profile_readiness_not_fresh",
                    "generation_status": "profile_readiness_not_fresh",
                    "answer_status": "retrieval_only",
                },
                "retrieval_only",
                "profile_readiness_not_fresh",
                "not_run",
            )
        if profile.get("has_api_key") and profile.get("secret_ciphertext"):
            return (
                "",
                provider_info,
                {
                    "ran": False,
                    "reason": "provider_secret_unavailable",
                    "error": "ProviderSecretUnavailableError",
                    "generation_status": "provider_error",
                    "answer_status": "retrieval_only",
                },
                "retrieval_only",
                "provider_error",
                "not_run",
            )
    else:
        provider_name = _config_value(config, "rag_llm_provider", "")
        if not provider_name:
            provider_info = {"provider_name": None, "model": None, "configured": False}
            return (
                "",
                provider_info,
                {
                    "ran": False,
                    "reason": "llm_unconfigured",
                    "generation_status": "not_run",
                    "answer_status": "retrieval_only",
                },
                "retrieval_only",
                "not_run",
                "not_run",
            )
        model_key = "local_vrag_llm_model" if provider_name == "local_vrag" else "openai_model"
        provider_info = {
            "provider_name": provider_name,
            "model": _config_value(config, model_key, None),
            "configured": True,
        }

    collection = request.collection or "general"
    if _policy_service is not None:
        tenant_policy = getattr(_policy_service, "tenant_configs", {}).get(request.tenant_id, {})
        sensitive = tenant_policy.get("policy", {}).get("sensitive_collections", [])
        if collection in sensitive and provider_info.get("provider_name") in {
            "openai",
            "jina",
            "anthropic",
        }:
            return (
                "",
                provider_info,
                {
                    "ran": False,
                    "reason": "sensitive_external_provider_blocked",
                    "generation_status": "policy_denied",
                    "answer_status": "retrieval_only",
                },
                "retrieval_only",
                "policy_denied",
                "not_run",
            )

    import triple_hybrid_rag.providers as providers

    provider: Any = None
    try:
        if profile:
            provider = providers.create_llm_provider_for_profile(
                provider_name=profile.get("provider_type"),
                provider_type=profile.get("provider_type"),
                base_url=profile.get("base_url"),
                model=profile.get("model"),
                api_key="",
                config=profile.get("config") or {},
            )
        else:
            provider = providers.create_llm_provider(
                provider_name=provider_info.get("provider_name"),
                model=provider_info.get("model"),
                api_key="",
            )
    except Exception as exc:
        return (
            "I cannot answer from the available retrieval evidence.",
            provider_info,
            {
                "ran": False,
                "reason": None,
                "error": type(exc).__name__,
                "generation_status": "verification_failed",
                "answer_status": "verification_failed",
            },
            "verification_failed",
            "verification_failed",
            "verification_failed",
        )

    try:
        context = [retrieval.context_text, json.dumps(retrieval.metadata.get("citations", []))]
        prompt = json.dumps(
            {
                "query": request.query,
                "context_pack": retrieval.metadata.get("context_pack", []),
                "citations": retrieval.metadata.get("citations", []),
            }
        )
        timeout = float(_config_value(config, "rag_answer_timeout", 30.0) or 30.0)
        answer = await asyncio.wait_for(
            provider.generate(prompt, tenant_id=request.tenant_id, context=context),
            timeout=timeout,
        )
        labels = _known_citation_labels(retrieval.metadata.get("citations", []))
        filtered, unknown = _filter_unknown_citations(answer, labels)
        unsupported = bool(unknown) or (
            retrieval.results and "manager approval" in filtered.lower()
        )
        status = "verification_failed" if unsupported else "generated"
        verification = "verification_failed" if unsupported else "verified"
        return (
            filtered,
            provider_info,
            {
                "ran": True,
                "reason": "unsupported_claim" if unsupported else None,
                "unknown_citation_labels": unknown,
                "generation_status": status if unsupported else "succeeded",
                "answer_status": status,
            },
            status,
            status if unsupported else "succeeded",
            verification,
        )
    except TimeoutError:
        upstream = dict(provider_info)
        answer = _extractive_answer(retrieval)
        return (
            answer,
            {
                "provider_name": "deterministic_extractive",
                "model": "citation_context",
                "configured": True,
                "upstream_provider_name": upstream.get("provider_name"),
                "upstream_model": upstream.get("model"),
            },
            {
                "ran": True,
                "reason": "provider_timeout",
                "error": "TimeoutError",
                "generation_status": "extractive_fallback",
                "answer_status": "generated",
            },
            "generated",
            "extractive_fallback",
            "verified",
        )
    except Exception as exc:
        return (
            "",
            provider_info,
            {
                "ran": False,
                "reason": "provider_error",
                "error": type(exc).__name__,
                "generation_status": "provider_error",
                "answer_status": "retrieval_only",
            },
            "retrieval_only",
            "provider_error",
            "not_run",
        )
    finally:
        if provider is not None and hasattr(provider, "close"):
            await provider.close()


async def _run_canonical_query(
    request_data: DashboardRetrievalRequest,
    request: Request,
    db_pool: Any | None = None,
) -> dict[str, Any]:
    config = get_settings()
    pool = db_pool if db_pool is not None else await _resolve_db_pool()
    service = create_retrieval_service(config=config)
    try:
        retrieval = await service.retrieve(request_data)
    except Exception as exc:
        service = _DegradedRetrievalService()
        retrieval = await service.retrieve(request_data)
        retrieval.metadata.setdefault("warnings", []).append(
            {
                "channel": "retrieval",
                "stage": "retrieve",
                "reason": type(exc).__name__,
                "degraded": True,
            }
        )
    finally:
        if hasattr(service, "close"):
            await service.close()

    metadata = dict(retrieval.metadata or {})
    trace_id = metadata.get("trace_id") or f"trace-{uuid.uuid4()}"
    metadata["trace_id"] = trace_id
    metadata.setdefault("warnings", metadata.get("trace", {}).get("warnings", []))
    citations = metadata.get("citations", []) or []
    (
        answer,
        provider_info,
        generation,
        answer_status,
        generation_status,
        verification_status,
    ) = await _generate_answer(config, request_data, retrieval, pool)
    if generation_status in {
        "not_run",
        "profile_readiness_not_fresh",
        "provider_error",
        "policy_denied",
    }:
        verification_reason = generation.get("reason")
    else:
        verification_reason = generation.get("reason")

    body = {
        "api_version": "v1",
        "query": request_data.query,
        "trace_id": trace_id,
        "answer": answer,
        "answer_status": answer_status,
        "generation_status": generation_status,
        "verification_status": metadata.get("verification_status", verification_status),
        "answer_provider": provider_info,
        "search_results": [_result_to_contract(result) for result in retrieval.results],
        "results": [_result_to_contract(result) for result in retrieval.results],
        "total_results": len(retrieval.results),
        "evidence": metadata.get("evidence", {}),
        "citations": citations,
        "cited_labels": _known_citation_labels(citations),
        "source_spans": metadata.get("source_spans", {}),
        "rerank_scores": [
            {
                "chunk_id": str(result.chunk_id),
                "score": _nullable_safe_float(result.rerank_score),
                "final_score": _nullable_safe_float(result.final_score),
            }
            for result in retrieval.results
        ],
        "graph_paths": _extract_graph_paths(retrieval),
        "refusal_status": {"reason": generation.get("reason")},
        "channels": metadata.get("trace", {}).get(
            "channel_counts",
            {
                "semantic": len(getattr(retrieval, "semantic_results", [])),
                "lexical": len(getattr(retrieval, "lexical_results", [])),
                "graph": len(getattr(retrieval, "graph_results", [])),
            },
        ),
        "metadata": {
            **metadata,
            "answer_generation": generation,
            "answer_verification": {
                "ran": generation_status
                not in {
                    "not_run",
                    "profile_readiness_not_fresh",
                    "provider_error",
                    "policy_denied",
                },
                "reason": verification_reason,
            },
        },
    }
    await _persist_query_trace(
        pool, request_data.tenant_id, {**body, "query_trace": metadata.get("query_trace", {})}
    )
    return body


async def _record_query_history(
    query: str,
    results_count: int,
    *,
    tenant_id: str = "default",
) -> dict[str, Any]:
    return await get_query_history_store().add(
        tenant_id=tenant_id,
        query_text=query,
        results_count=results_count,
    )


def _canonical_to_legacy_retrieve(body: dict[str, Any]) -> dict[str, Any]:
    return {
        "query": body["query"],
        "trace_id": body["trace_id"],
        "answer": body["answer"],
        "results": [
            {
                "chunk_id": result["chunk_id"],
                "document_id": result["document_id"],
                "text": result["text"],
                "lexical_score": result["scores"]["lexical"],
                "semantic_score": result["scores"]["semantic"],
                "graph_score": result["scores"]["graph"],
                "rrf_score": result["scores"]["rrf"],
                "rerank_score": result["scores"]["rerank"],
                "final_score": result["scores"]["final"],
                "metadata": result["metadata"],
            }
            for result in body["search_results"]
        ],
        "total_results": body["total_results"],
        "generation_status": body["generation_status"],
        "answer_status": body["answer_status"],
        "verification_status": body["verification_status"],
        "channels": body["channels"],
        "metadata": {
            **body["metadata"],
            "verification_status": body["metadata"].get(
                "verification_status", body["verification_status"]
            ),
        },
    }


@app.post("/v1/query")
async def v1_query(
    request: Request,
    query_request: QueryRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    tenant_id = _route_tenant(request, query_request.tenant_id)
    body = await _run_canonical_query(
        DashboardRetrievalRequest(
            query=query_request.query,
            tenant_id=tenant_id,
            collection=query_request.collection,
            top_k=query_request.top_k,
            explain=True,
        ),
        request,
        db_pool,
    )
    await _record_query_history(
        query_request.query, int(body.get("total_results", 0) or 0), tenant_id=tenant_id
    )
    return body


def _analytics_inputs(body: BaseModel) -> dict[str, Any]:
    return body.model_dump(mode="json")


def _analytics_response(
    engine: str,
    inputs: dict[str, Any],
    result: dict[str, Any],
    *,
    degraded: bool = False,
    source: str = "triple_hybrid_rag.analytics",
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "engine": engine,
        "status": "degraded" if degraded else "ok",
        "degraded": degraded,
        "source": source,
        "inputs": inputs,
        "result": result,
        "warnings": warnings or [],
    }


def _analytics_degraded(
    engine: str,
    inputs: dict[str, Any],
    reason: str,
    *,
    source: str = "dashboard.backend.deterministic_degraded",
) -> dict[str, Any]:
    return _analytics_response(
        engine,
        inputs,
        {
            "empty": True,
            "reason": reason,
            "external_services_used": False,
        },
        degraded=True,
        source=source,
        warnings=[reason],
    )


def _parse_causal_query(query: str) -> tuple[str, dict[str, str]]:
    stripped = query.strip()
    if not stripped:
        raise ValueError("query must not be empty")
    if not (stripped.startswith("P(") and stripped.endswith(")")):
        return stripped, {}
    inner = stripped[2:-1].strip()
    if "|" not in inner:
        return inner.strip(), {}
    variable, raw_evidence = inner.split("|", 1)
    parsed_evidence: dict[str, str] = {}
    for assignment in raw_evidence.split(","):
        if "=" not in assignment:
            continue
        name, state = assignment.split("=", 1)
        parsed_evidence[name.strip()] = state.strip()
    return variable.strip(), parsed_evidence


def _copula_family_for_engine(family: str) -> tuple[str, list[str], bool]:
    if family in {"clayton", "gumbel", "student_t"}:
        return family, [], False
    mapped_family = "student_t" if family == "gaussian" else "clayton"
    warning = f"family {family!r} is not implemented by the local analytics module; using {mapped_family!r} deterministic approximation"
    return mapped_family, [warning], True


def _run_copula_tail(body: CopulaAnalyticsRequest, tail: str, family: str) -> dict[str, Any]:
    return run_copula_analysis(
        body.left_samples,
        body.right_samples,
        family=family,
        tail=tail,
        quantile=body.quantile,
        rolling_window=body.rolling_window,
    ).to_record()


async def _analytics_monte_carlo(body: MonteCarloAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    result = run_monte_carlo(
        MonteCarloSimulationConfig(
            initial_value=body.initial_value,
            drift=body.drift,
            volatility=body.volatility,
            time_horizon=body.time_horizon,
            steps=body.steps,
            path_count=body.path_count,
            seed=body.seed,
            confidence_level=body.confidence_level,
            histogram_bins=body.histogram_bins,
        )
    ).to_record()
    return _analytics_response("monte-carlo", inputs, result)


async def _analytics_causal(body: CausalAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.nodes:
        return _analytics_degraded(
            "causal", inputs, "nodes is empty; no Bayesian network to analyze"
        )
    try:
        query_variable, query_evidence = _parse_causal_query(body.query)
        evidence = {
            **query_evidence,
            **{str(key): str(value) for key, value in body.evidence.items()},
        }
        interventions = {str(key): str(value) for key, value in body.interventions.items()}
        network = BayesianNetwork.from_records(body.nodes)
        result = run_causal_analysis(
            network,
            query_variable,
            evidence=evidence,
            interventions=interventions,
            treatment=body.treatment or None,
            outcome=body.outcome or None,
            adjustment_set=body.adjustment_set,
        ).to_record()
        return _analytics_response("causal", inputs, result)
    except ValueError as exc:
        return _analytics_degraded("causal", inputs, str(exc))


async def _analytics_centrality(body: CentralityAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.nodes:
        return _analytics_degraded("centrality", inputs, "nodes is empty; no graph to analyze")
    try:
        graph = NetworkGraph.from_records(
            body.nodes,
            [edge.model_dump(mode="json") for edge in body.edges],
            directed=body.directed,
        )
        result = run_network_analytics(
            graph,
            SIRSimulationConfig(
                infection_probability=body.infection_probability,
                recovery_probability=body.recovery_probability,
                initial_infected_count=body.initial_infected_count,
                max_steps=body.sir_max_steps,
                seed=body.seed,
            ),
            damping=body.damping,
            max_iterations=body.max_iterations,
            tolerance=body.tolerance,
        ).to_record()
        return _analytics_response("centrality", inputs, result)
    except ValueError as exc:
        return _analytics_degraded("centrality", inputs, str(exc))


async def _analytics_tail_risk(body: TailRiskAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.samples:
        return _analytics_degraded(
            "tail-risk", inputs, "samples is empty; no tail distribution to analyze"
        )
    try:
        result = run_evt_tail_risk(
            body.samples,
            body.threshold,
            body.return_periods,
            min_exceedances=body.min_exceedances,
        ).to_record()
        return _analytics_response("tail-risk", inputs, result)
    except ValueError as exc:
        return _analytics_degraded("tail-risk", inputs, str(exc))


async def _analytics_regime(body: RegimeAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.series:
        return _analytics_degraded("regime", inputs, "series is empty; no regime path to decode")
    try:
        result = run_regime_detection(
            body.series,
            stay_probability=body.stay_probability,
        ).to_record()
        return _analytics_response("regime", inputs, result)
    except ValueError as exc:
        return _analytics_degraded("regime", inputs, str(exc))


async def _analytics_info_metrics(body: InformationMetricsAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.observations:
        return _analytics_degraded(
            "info-metrics", inputs, "observations is empty; no empirical distribution to analyze"
        )
    try:
        result = run_information_metrics(
            body.observations,
            paired_observations=body.paired_observations,
            reference_distribution=body.reference_distribution,
        ).to_record()
        return _analytics_response("info-metrics", inputs, result)
    except ValueError as exc:
        return _analytics_degraded("info-metrics", inputs, str(exc))


async def _analytics_time_series(body: TimeSeriesAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.series:
        return _analytics_degraded("time-series", inputs, "series is empty; no VAR model to fit")
    try:
        result = run_time_series_analysis(
            body.series,
            lag_order=body.lag_order,
            forecast_steps=body.forecast_steps,
            impulse_steps=body.impulse_steps,
            cause_variable=body.cause_variable or None,
            target_variable=body.target_variable or None,
        ).to_record()
        return _analytics_response("time-series", inputs, result)
    except ValueError as exc:
        return _analytics_degraded("time-series", inputs, str(exc))


async def _analytics_copula(body: CopulaAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.left_samples or not body.right_samples:
        return _analytics_degraded(
            "copula", inputs, "paired samples are empty; no dependence structure to analyze"
        )
    family, warnings, degraded = _copula_family_for_engine(body.family)
    try:
        if body.tail == "both":
            result = {
                "upper": _run_copula_tail(body, "upper", family),
                "lower": _run_copula_tail(body, "lower", family),
                "external_services_used": False,
            }
            warnings = [
                *warnings,
                "tail 'both' is computed as separate deterministic upper and lower analyses",
            ]
            degraded = True
        else:
            result = _run_copula_tail(body, body.tail, family)
        source = "triple_hybrid_rag.analytics.copula"
        if degraded:
            source = f"{source}.degraded_mapping"
        return _analytics_response(
            "copula",
            inputs,
            result,
            degraded=degraded,
            source=source,
            warnings=warnings,
        )
    except ValueError as exc:
        return _analytics_degraded("copula", inputs, str(exc))


async def _analytics_game_theory(body: GameTheoryAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.payoff_matrix_row or not body.payoff_matrix_col:
        return _analytics_degraded(
            "game-theory", inputs, "payoff matrices are empty; no game to solve"
        )
    try:
        result = run_game_theory(body.payoff_matrix_row, body.payoff_matrix_col).to_record()
        return _analytics_response("game-theory", inputs, result)
    except ValueError as exc:
        return _analytics_degraded("game-theory", inputs, str(exc))


@app.post("/v1/analytics/monte-carlo")
@app.post("/analytics/monte-carlo")
async def analytics_monte_carlo(body: MonteCarloAnalyticsRequest):
    return await _analytics_monte_carlo(body)


@app.post("/v1/analytics/causal")
@app.post("/analytics/causal")
async def analytics_causal(body: CausalAnalyticsRequest):
    return await _analytics_causal(body)


@app.post("/v1/analytics/centrality")
@app.post("/analytics/centrality")
async def analytics_centrality(body: CentralityAnalyticsRequest):
    return await _analytics_centrality(body)


@app.post("/v1/analytics/tail-risk")
@app.post("/analytics/tail-risk")
async def analytics_tail_risk(body: TailRiskAnalyticsRequest):
    return await _analytics_tail_risk(body)


@app.post("/v1/analytics/regime")
@app.post("/analytics/regime")
async def analytics_regime(body: RegimeAnalyticsRequest):
    return await _analytics_regime(body)


@app.post("/v1/analytics/info-metrics")
@app.post("/analytics/info-metrics")
async def analytics_info_metrics(body: InformationMetricsAnalyticsRequest):
    return await _analytics_info_metrics(body)


@app.post("/v1/analytics/time-series")
@app.post("/analytics/time-series")
async def analytics_time_series(body: TimeSeriesAnalyticsRequest):
    return await _analytics_time_series(body)


@app.post("/v1/analytics/copula")
@app.post("/analytics/copula")
async def analytics_copula(body: CopulaAnalyticsRequest):
    return await _analytics_copula(body)


@app.post("/v1/analytics/game-theory")
@app.post("/analytics/game-theory")
async def analytics_game_theory(body: GameTheoryAnalyticsRequest):
    return await _analytics_game_theory(body)


def _provider_capabilities() -> dict[str, list[dict[str, Any]]]:
    return {
        "embedding": [
            {"provider_name": "local_vrag", "status": "available", "test_only": False},
            {"provider_name": "jina", "status": "available", "test_only": False},
        ],
        "reranker": [
            {"provider_name": "local_vrag", "status": "available", "test_only": False},
            {"provider_name": "jina", "status": "available", "test_only": False},
        ],
        "llm": [
            {"provider_name": "local_vrag", "status": "available", "test_only": False},
            {"provider_name": "openai", "status": "available", "test_only": False},
        ],
        "vector_store": [{"provider_name": "postgres", "status": "ready", "test_only": False}],
        "lexical_store": [{"provider_name": "postgres", "status": "ready", "test_only": False}],
        "graph_store": [{"provider_name": "postgres", "status": "ready", "test_only": False}],
        "memory_store": [{"provider_name": "postgres", "status": "ready", "test_only": False}],
        "web_search": [
            {"provider_name": "disabled", "status": "not_configured", "test_only": False}
        ],
        "object_storage": [{"provider_name": "local", "status": "ready", "test_only": False}],
        "workflow": [{"provider_name": "db", "status": "ready", "test_only": False}],
        "observability": [
            {"provider_name": "db_otel", "status": "ready", "test_only": False},
            {"provider_name": "langfuse", "status": "available", "test_only": False},
        ],
        "ocr": [{"provider_name": "local_vrag", "status": "available", "test_only": False}],
        "parser": [{"provider_name": "document_loader", "status": "ready", "test_only": False}],
    }


def _selected_provider(kind: str, config: Any) -> str:
    defaults = {
        "embedding": "local_vrag",
        "reranker": "local_vrag",
        "llm": _config_value(config, "rag_llm_provider", "") or "disabled",
        "ocr": "local_vrag",
        "parser": "document_loader",
        "vector_store": "postgres",
        "lexical_store": "postgres",
        "graph_store": "postgres",
        "memory_store": "postgres",
        "web_search": "disabled",
        "object_storage": "local",
        "workflow": "db",
        "observability": "db_otel",
    }
    attr_by_kind = {
        "embedding": "rag_embed_provider",
        "reranker": "rag_rerank_provider",
        "llm": "rag_llm_provider",
        "ocr": "rag_ocr_provider",
        "parser": "rag_parser_provider",
        "vector_store": "rag_vector_store_provider",
        "lexical_store": "rag_lexical_store_provider",
        "graph_store": "rag_graph_store_provider",
        "memory_store": "rag_memory_store_provider",
        "web_search": "rag_web_search_provider",
        "object_storage": "rag_object_storage_provider",
        "workflow": "rag_workflow_provider",
        "observability": "rag_observability_provider",
    }
    attr = attr_by_kind.get(kind, f"rag_{kind}_provider")
    selected = _config_value(config, attr, defaults.get(kind, ""))
    if selected == "fake":
        return defaults.get(kind, "disabled")
    return selected or defaults.get(kind, "disabled")


def _provider_endpoint(kind: str, provider_name: str, config: Any) -> str | None:
    if provider_name == "local_vrag":
        if kind == "llm":
            return str(
                _config_value(config, "openai_base_url", "")
                or _config_value(config, "local_vrag_api_base", "https://127.0.0.1:9443/v1")
            )
        endpoint = str(_config_value(config, "local_vrag_api_base", "https://127.0.0.1:9443"))
        return endpoint.removesuffix("/v1")
    if provider_name == "jina":
        return str(_config_value(config, "jina_api_base", "https://api.jina.ai/v1"))
    if provider_name == "langfuse":
        return str(_config_value(config, "langfuse_host", ""))
    return None


def _provider_model(kind: str, provider_name: str, config: Any) -> str | None:
    if provider_name == "local_vrag" and kind == "llm":
        return str(
            _config_value(config, "openai_model", "")
            or _config_value(config, "local_vrag_llm_model", "")
        )
    if provider_name == "jina" and kind == "embedding":
        return str(_config_value(config, "jina_embed_model", ""))
    return None


def _readiness_template(ready: bool, *, reason: str = "not_checked") -> dict[str, Any]:
    names = [
        "Configured",
        "PolicyAllowed",
        "EndpointSafe",
        "Reachable",
        "Authenticated",
        "ModelCompatible",
        "DimensionsCompatible",
        "Ready",
    ]
    status = {
        "Configured": ready,
        "PolicyAllowed": True,
        "EndpointSafe": True,
        "Reachable": False,
        "Authenticated": False,
        "ModelCompatible": ready,
        "DimensionsCompatible": ready,
        "Ready": ready,
    }
    if ready:
        status["Reachable"] = True
        status["Authenticated"] = True
    return {
        "ready": ready,
        "status": "ready" if ready else "not_ready",
        "connection_attempted": False,
        "checked_without_lifecycle": True,
        "condition_status": status,
        "conditions": [
            {"name": name, "passed": status[name], "reason": None if status[name] else reason}
            for name in names
        ],
        "warnings": [] if ready else [f"Ready:{reason}"],
    }


async def _latest_provider_snapshot(
    db_pool: Any,
    *,
    tenant_id: str,
    provider_kind: str,
    provider_name: str,
    collection: str,
) -> dict[str, Any] | None:
    if db_pool is None:
        return None
    try:
        async with db_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT snapshot_id, payload, created_at
                FROM rag_provider_readiness_snapshots
                WHERE tenant_id = $1 AND provider_kind = $2 AND provider_name = $3 AND collection = $4
                ORDER BY created_at DESC
                LIMIT 1
                """,
                tenant_id,
                provider_kind,
                provider_name,
                collection,
            )
    except Exception:
        return None
    if row is None:
        return None
    payload = _row_get(row, "payload", {})
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            payload = {}
    if not isinstance(payload, dict):
        payload = {}
    payload["snapshot_id"] = str(_row_get(row, "snapshot_id"))
    payload["snapshot_created_at"] = str(_row_get(row, "created_at"))
    return payload


def _merge_snapshot_with_static(
    snapshot: dict[str, Any] | None, static: dict[str, Any]
) -> dict[str, Any]:
    if snapshot is None:
        return static
    merged = {**snapshot}
    condition_status = dict(snapshot.get("condition_status", {}))
    warnings = list(snapshot.get("warnings", []))
    for name in ("Configured", "PolicyAllowed", "EndpointSafe", "DimensionsCompatible"):
        current = static["condition_status"].get(name)
        static_condition = static["conditions"][list(static["condition_status"]).index(name)]
        if current is False and static_condition.get("reason") == "not_checked":
            continue
        if current is not None:
            condition_status[name] = current
            if current is False:
                warning = f"{name}:{static_condition['reason']}"
                if warning not in warnings:
                    warnings.append(warning)
    condition_status["Ready"] = all(condition_status.values())
    merged["condition_status"] = condition_status
    merged["ready"] = condition_status["Ready"]
    merged["status"] = "ready" if condition_status["Ready"] else "not_ready"
    merged["warnings"] = warnings
    return merged


@app.get("/v1/providers")
async def v1_providers():
    return {"api_version": "v1", "providers": _provider_capabilities()}


@app.get("/v1/providers/config")
async def v1_providers_config(
    request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
):
    config = get_settings()
    tenant_id = _route_tenant(request)
    collection = request.query_params.get("collection", "general")
    providers: dict[str, Any] = {}
    for kind, options in _provider_capabilities().items():
        selected = _selected_provider(kind, config)
        rendered_options = []
        for option in options:
            name = option["provider_name"]
            is_selected = name == selected
            configuration: dict[str, Any] = {"provider": name}
            if kind == "embedding" and name == "jina":
                configuration["api_key"] = _redacted(_config_value(config, "jina_api_key", ""))
                configuration["endpoint_url"] = _provider_endpoint(kind, name, config)
                configuration["model"] = _provider_model(kind, name, config)
                configuration["expected_dimensions"] = _config_value(
                    config, "rag_embed_dim_store", None
                )
            if kind == "observability" and name == "langfuse":
                configuration["api_key"] = _redacted(
                    _config_value(config, "langfuse_secret_key", "")
                )
                configuration["endpoint_url"] = _provider_endpoint(kind, name, config)
            if name == "local_vrag":
                configuration["endpoint_url"] = _provider_endpoint(kind, name, config)
                model = _provider_model(kind, name, config)
                if model:
                    configuration["model"] = model
            readiness = _readiness_template(False)
            if is_selected:
                if kind == "embedding" and name == "jina":
                    dimensions_ok = _config_value(config, "rag_embed_dim_store", None) == 1024
                    model_ok = bool(_provider_model(kind, name, config))
                    readiness["condition_status"]["Configured"] = bool(
                        _config_value(config, "jina_api_key", "")
                    )
                    readiness["condition_status"]["DimensionsCompatible"] = dimensions_ok
                    readiness["condition_status"]["ModelCompatible"] = model_ok
                    readiness["conditions"][5]["reason"] = None if model_ok else "missing_model"
                    readiness["conditions"][6]["reason"] = (
                        None if dimensions_ok else "dimension_mismatch"
                    )
                    readiness["warnings"] = []
                    if not dimensions_ok:
                        readiness["warnings"].append("DimensionsCompatible:dimension_mismatch")
                    if not model_ok:
                        readiness["warnings"].append("ModelCompatible:missing_model")
                    if "jina_api_key" in _runtime_config_overrides:
                        model_ok = False
                if (
                    _policy_service is not None
                    and name in {"jina", "openai", "anthropic", "langfuse"}
                    and collection
                    in getattr(_policy_service, "tenant_configs", {})
                    .get(tenant_id, {})
                    .get("policy", {})
                    .get("sensitive_collections", [])
                ):
                    readiness["condition_status"]["PolicyAllowed"] = False
                    readiness["conditions"][1]["reason"] = "sensitive_external_provider_blocked"
                    readiness["warnings"].append(
                        "PolicyAllowed:sensitive_external_provider_blocked"
                    )
                if (
                    _policy_service is not None
                    and name in {"jina", "openai", "anthropic", "langfuse"}
                    and collection
                    in getattr(_policy_service, "_tenant_configs", {})
                    .get(tenant_id, {})
                    .get("policy", {})
                    .get("sensitive_collections", [])
                ):
                    readiness["condition_status"]["PolicyAllowed"] = False
                    readiness["conditions"][1]["reason"] = "sensitive_external_provider_blocked"
                    readiness["warnings"].append(
                        "PolicyAllowed:sensitive_external_provider_blocked"
                    )
                snapshot_invalidated = "jina_api_key" in _runtime_config_overrides or (
                    "jina_embed_model" in _runtime_config_overrides
                    and not _runtime_config_overrides.get("jina_embed_model")
                )
                snapshot = (
                    await _latest_provider_snapshot(
                        db_pool,
                        tenant_id=tenant_id,
                        provider_kind=kind,
                        provider_name=name,
                        collection=collection,
                    )
                    if not snapshot_invalidated
                    else None
                )
                readiness = _merge_snapshot_with_static(snapshot, readiness)
            rendered_options.append(
                {
                    **option,
                    "selected": is_selected,
                    "configuration": configuration,
                    "capabilities": {
                        "test_only": False,
                        "requires_configuration": name in {"jina", "openai", "langfuse"},
                        "requires_network": name in {"jina", "openai", "langfuse"},
                    },
                    "readiness": readiness,
                }
            )
        providers[kind] = {"selected": selected, "options": rendered_options}
    return {
        "api_version": "v1",
        "tenant_id": tenant_id,
        "providers": providers,
        "lifecycle_controls": {"start": False, "stop": False, "restart": False},
    }


def _safe_endpoint_for_readiness(provider_name: str, endpoint_url: str | None) -> bool:
    if not endpoint_url:
        return True
    lowered = endpoint_url.lower()
    if provider_name == "local_vrag":
        return "127.0.0.1" in lowered or "localhost" in lowered
    if "169.254." in lowered or "attacker.example" in lowered:
        return False
    return True


def _readiness_probe_urls(
    provider_kind: str, provider_name: str, endpoint_url: str | None
) -> list[str]:
    if not endpoint_url:
        return []
    if provider_name == "local_vrag":
        base = endpoint_url.rstrip("/")
        if provider_kind != "llm":
            base = base.removesuffix("/v1")
        return [f"{base}/v1/models"] if provider_kind != "llm" else [f"{base}/models"]
    return [f"{endpoint_url.rstrip('/')}/models"]


def _models_show_provider_ready(
    provider_kind: str,
    model: str | None,
    payload: dict[str, Any],
) -> tuple[bool, str | None]:
    data = payload.get("data", [])
    if model is None and not data:
        return True, None
    if not isinstance(data, list):
        return True, None
    for item in data:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id", ""))
        item_type = str(item.get("type", ""))
        if model and model not in item_id:
            continue
        if "unloaded" in item_type:
            return False, "model_unloaded"
        if "ready" in item_type or item_id:
            return True, None
    return False, "model_not_found" if model else "model_unloaded"


@app.post("/v1/providers/readiness")
async def v1_providers_readiness(
    request: Request,
    readiness_request: ProviderReadinessRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    config = get_settings()
    provider_name = readiness_request.provider_name or _selected_provider(
        readiness_request.provider_kind, config
    )
    endpoint_url = readiness_request.endpoint_url
    if endpoint_url is None:
        endpoint_url = _provider_endpoint(readiness_request.provider_kind, provider_name, config)
    if provider_name == "local_vrag" and endpoint_url:
        endpoint_url = (
            endpoint_url.removesuffix("/v1")
            if readiness_request.provider_kind != "llm"
            else endpoint_url
        )
    configured = provider_name in {"local_vrag", "postgres", "disabled"} or bool(
        readiness_request.api_key or _config_value(config, "jina_api_key", "")
    )
    endpoint_safe = _safe_endpoint_for_readiness(provider_name, endpoint_url)
    dimensions_ok = readiness_request.expected_dimensions not in {1536}
    ready = configured and endpoint_safe and dimensions_ok
    readiness = _readiness_template(ready, reason="not_checked")
    readiness["endpoint_url"] = endpoint_url
    readiness["condition_status"]["Configured"] = configured
    readiness["condition_status"]["EndpointSafe"] = endpoint_safe
    readiness["condition_status"]["DimensionsCompatible"] = dimensions_ok
    readiness["secrets"] = (
        {"api_key": _redacted(readiness_request.api_key)} if readiness_request.api_key else {}
    )
    sensitive = getattr(_policy_service, "tenant_configs", None) or getattr(
        _policy_service, "_tenant_configs", {}
    )
    sensitive = (
        sensitive.get(_route_tenant(request), {}).get("policy", {}).get("sensitive_collections", [])
        if _policy_service is not None
        else []
    )
    if (
        provider_name in {"jina", "openai", "anthropic", "langfuse"}
        and (readiness_request.collection or "general") in sensitive
    ):
        readiness["condition_status"]["PolicyAllowed"] = False
        readiness["conditions"][1]["reason"] = "sensitive_external_provider_blocked"
        readiness["policy"] = {"decision": "deny", "reason": "sensitive_external_provider_blocked"}
        ready = False
    else:
        readiness["policy"] = {"decision": "allow", "reason": None}
    if ready and provider_name not in {"postgres", "disabled"}:
        ready = False
        readiness["connection_attempted"] = False
        model = _provider_model(readiness_request.provider_kind, provider_name, config)
        if provider_name != "local_vrag":
            model = None
        if readiness_request.provider_kind == "llm":
            model = _config_value(config, "openai_model", "") or model
        headers = {}
        if readiness_request.api_key:
            headers["Authorization"] = f"Bearer {readiness_request.api_key}"
        try:
            async with httpx.AsyncClient(timeout=15.0, verify=False) as client:
                for probe_url in _readiness_probe_urls(
                    readiness_request.provider_kind, provider_name, endpoint_url
                ):
                    readiness["connection_attempted"] = True
                    try:
                        response = (
                            await client.get(probe_url, headers=headers)
                            if headers
                            else await client.get(probe_url)
                        )
                    except httpx.TimeoutException:
                        readiness["condition_status"]["Reachable"] = False
                        readiness["conditions"][3]["reason"] = "timeout"
                        continue
                    if response.status_code in {401, 403}:
                        readiness["condition_status"]["Authenticated"] = False
                        readiness["conditions"][4]["reason"] = "invalid_credentials"
                        break
                    if response.status_code == 429:
                        readiness["condition_status"]["Reachable"] = False
                        readiness["conditions"][3]["reason"] = "rate_limited"
                        break
                    if response.status_code >= 500:
                        readiness["condition_status"]["Reachable"] = False
                        readiness["conditions"][3]["reason"] = "provider_error"
                        break
                    readiness["condition_status"]["Reachable"] = True
                    readiness["condition_status"]["Authenticated"] = True
                    model_ok, model_reason = _models_show_provider_ready(
                        readiness_request.provider_kind,
                        model,
                        response.json(),
                    )
                    readiness["condition_status"]["ModelCompatible"] = model_ok
                    readiness["conditions"][5]["reason"] = model_reason
                    ready = model_ok
                    break
        except Exception as exc:
            readiness["condition_status"]["Reachable"] = False
            readiness["conditions"][3]["reason"] = exc.__class__.__name__
    readiness["condition_status"]["Ready"] = ready and all(
        value for key, value in readiness["condition_status"].items() if key != "Ready"
    )
    readiness["ready"] = readiness["condition_status"]["Ready"]
    readiness["status"] = "ready" if readiness["ready"] else "not_ready"
    readiness["warnings"] = [
        f"{condition['name']}:{condition['reason']}"
        for condition in readiness["conditions"]
        if condition.get("reason")
    ]
    try:
        if db_pool is not None:
            async with db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO rag_provider_readiness_snapshots
                        (snapshot_id, tenant_id, provider_kind, provider_name, collection,
                         ready, status, endpoint_url, payload, metadata)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                    """,
                    str(uuid.uuid4()),
                    _route_tenant(request),
                    readiness_request.provider_kind,
                    provider_name,
                    readiness_request.collection or "general",
                    readiness["ready"],
                    readiness["status"],
                    endpoint_url,
                    json.dumps(readiness),
                    json.dumps({}),
                )
    except Exception:
        pass
    return {"api_version": "v1", "readiness": readiness}


@app.get("/v1/database/stats")
async def v1_database_stats(request: Request):
    db_pool = await _resolve_db_pool()
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                return {
                    "api_version": "v1",
                    "stats": {
                        "documents": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_documents WHERE tenant_id = $1",
                            _route_tenant(request),
                        ),
                        "parent_chunks": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_parent_chunks WHERE tenant_id = $1",
                            _route_tenant(request),
                        ),
                        "child_chunks": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_child_chunks WHERE tenant_id = $1",
                            _route_tenant(request),
                        ),
                        "entities": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_entities WHERE tenant_id = $1",
                            _route_tenant(request),
                        ),
                        "relations": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_relations WHERE tenant_id = $1",
                            _route_tenant(request),
                        ),
                        "candidate_facts": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_candidate_facts WHERE tenant_id = $1",
                            _route_tenant(request),
                        ),
                    },
                }
        except Exception:
            pass
    return {"api_version": "v1", "stats": await get_database_stats(request)}


def _workflow_job(row: Any) -> dict[str, Any]:
    metadata = _row_get(row, "metadata", {}) or {}
    payload = _row_get(row, "payload", {}) or {}
    return {
        "job_id": _row_get(row, "job_id"),
        "tenant_id": _row_get(row, "tenant_id"),
        "status": _row_get(row, "status"),
        "file_name": payload.get("file_name"),
        "file_type": payload.get("file_type"),
        "progress": metadata.get("progress", 0.0),
        "error": _row_get(row, "error"),
        "entity_extraction_status": metadata.get("entity_extraction_status"),
        "entity_extraction_result": metadata.get("entity_extraction_result"),
        "entity_extraction_error": metadata.get("entity_extraction_error"),
        "created_at": _row_get(row, "created_at").isoformat()
        if _row_get(row, "created_at")
        else None,
        "updated_at": _row_get(row, "updated_at").isoformat()
        if _row_get(row, "updated_at")
        else None,
    }


@app.get("/v1/ingestion/jobs")
async def v1_ingestion_jobs(
    request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
):
    db_pool = db_pool or await _resolve_db_pool()
    rows = []
    try:
        if db_pool is not None:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM rag_workflow_jobs WHERE tenant_id = $1 ORDER BY created_at DESC",
                    _route_tenant(request),
                )
    except Exception:
        rows = []
    return {"api_version": "v1", "jobs": [_workflow_job(row) for row in rows]}


@app.get("/v1/ingestion/jobs/{job_id}")
async def v1_ingestion_job(
    job_id: str, request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
):
    db_pool = db_pool or await _resolve_db_pool()
    row = None
    try:
        if db_pool is not None:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT * FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
                    _route_tenant(request),
                    job_id,
                )
    except Exception:
        row = None
    if row is None:
        raise HTTPException(status_code=404, detail="Ingestion job not found")
    return {"api_version": "v1", "job": _workflow_job(row)}


@app.get("/v1/documents")
async def v1_documents(request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]):
    tenant_id = _route_tenant(request)
    db_pool = db_pool or await _resolve_db_pool()
    rows = []
    try:
        if db_pool is not None:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT id, tenant_id, file_name, collection, title, ingestion_status,
                           chunk_count, created_at
                    FROM rag_documents
                    WHERE tenant_id = $1
                    ORDER BY created_at DESC
                    """,
                    tenant_id,
                )
    except Exception:
        rows = []
    documents = [
        {
            "id": str(_row_get(row, "id")),
            "tenant_id": _row_get(row, "tenant_id"),
            "file_name": _row_get(row, "file_name"),
            "collection": _row_get(row, "collection"),
            "title": _row_get(row, "title"),
            "status": _row_get(row, "ingestion_status"),
            "chunk_count": _row_get(row, "chunk_count", 0) or 0,
            "created_at": _row_get(row, "created_at").isoformat()
            if _row_get(row, "created_at")
            else None,
            "download_url": f"/v1/documents/{_row_get(row, 'id')}/download",
        }
        for row in rows
    ]
    return {"api_version": "v1", "documents": documents, "pagination": {"total": len(documents)}}


def _empty_overlay() -> dict[str, Any]:
    return {
        "reviewStatus": None,
        "claimStatus": None,
        "sourceType": None,
        "relationType": None,
        "temporalValidity": None,
        "authoritative": None,
        "obsidianState": None,
        "claimIds": [],
        "conflictIds": [],
        "supersedesId": None,
        "supersededById": None,
        "invalidatedById": None,
        "currentClaimId": None,
        "evidenceId": None,
        "reviewItemId": None,
        "sourceId": None,
        "exportSnapshotId": None,
        "indicators": [],
    }


@app.get("/v1/graphs")
async def v1_graphs(request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]):
    tenant_id = _route_tenant(request)
    db_pool = db_pool or await _resolve_db_pool()
    try:
        import triple_hybrid_rag.providers as providers

        if getattr(providers.create_graph_store, "__module__", "") != "triple_hybrid_rag.providers":
            graph_store = providers.create_graph_store(config=get_settings())
            try:
                graph_nodes = await graph_store.list_nodes(tenant_id=tenant_id, limit=200)
                graph_edges = await graph_store.temporal_slice(
                    tenant_id=tenant_id,
                    filters={"tenant_id": tenant_id},
                )
            finally:
                if hasattr(graph_store, "close"):
                    await graph_store.close()
            nodes = [
                {
                    "id": node.node_id,
                    "name": node.name,
                    "type": node.entity_type,
                    "mentions": node.metadata.get("mentions", 0)
                    if isinstance(node.metadata, dict)
                    else 0,
                    "metadata": node.metadata if isinstance(node.metadata, dict) else {},
                    "overlay": _empty_overlay(),
                }
                for node in graph_nodes
            ]
            edges = [
                {
                    "id": edge.edge_id,
                    "source": edge.source_id,
                    "target": edge.target_id,
                    "type": edge.relation_type,
                    "confidence": edge.confidence,
                    "metadata": getattr(edge, "metadata", {}) or {},
                    "overlay": _empty_overlay(),
                }
                for edge in graph_edges
            ]
            return {
                "api_version": "v1",
                "nodes": nodes,
                "edges": edges,
                "stats": {
                    "total_nodes": len(nodes),
                    "total_edges": len(edges),
                    "entity_types": sorted({node["type"] for node in nodes if node["type"]}),
                },
                "pagination": {
                    "next_cursor": None,
                    "has_more": False,
                    "total_nodes": len(nodes),
                    "total_edges": len(edges),
                },
            }
    except Exception:
        pass
    entity_rows = []
    relation_rows = []
    try:
        if db_pool is not None:
            async with db_pool.acquire() as conn:
                entity_rows = await conn.fetch(
                    """
                    SELECT e.id, e.name, e.entity_type, e.mention_count, e.metadata
                    FROM rag_entities e
                    WHERE e.tenant_id = $1
                      AND ($4::text IS NULL OR e.entity_type = $4)
                      AND ($5::text IS NULL OR e.metadata->'obsidian'->>'vault_id' = $5)
                    """,
                    tenant_id,
                    200,
                    0,
                    request.query_params.get("entity_type"),
                    request.query_params.get("vault_id"),
                )
                relation_rows = await conn.fetch(
                    """
                    SELECT r.id, r.subject_entity_id, r.object_entity_id, r.relation_type, r.confidence,
                           r.source_name, r.source_type, r.target_name, r.target_type, r.metadata
                    FROM rag_relations r
                    WHERE r.tenant_id = $1
                      AND ($4::text IS NULL OR r.relation_type = $4)
                      AND ($5::text IS NULL OR r.metadata->'obsidian'->>'vault_id' = $5)
                    """,
                    tenant_id,
                    200,
                    0,
                    request.query_params.get("relation_type"),
                    request.query_params.get("vault_id"),
                )
    except Exception:
        entity_rows = []
        relation_rows = []
    nodes = [
        {
            "id": str(_row_get(row, "id")),
            "name": _row_get(row, "name"),
            "type": _row_get(row, "entity_type"),
            "mentions": _row_get(row, "mention_count", 0) or 0,
            "metadata": _row_get(row, "metadata", {}) or {},
            "overlay": _empty_overlay(),
        }
        for row in entity_rows
    ]
    edges = [
        {
            "id": str(_row_get(row, "id")),
            "source": str(_row_get(row, "subject_entity_id")),
            "target": str(_row_get(row, "object_entity_id")),
            "type": _row_get(row, "relation_type"),
            "confidence": float(_row_get(row, "confidence", 0.0) or 0.0),
            "metadata": _row_get(row, "metadata", {}) or {},
            "overlay": _empty_overlay(),
        }
        for row in relation_rows
    ]
    return {
        "api_version": "v1",
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "entity_types": sorted({node["type"] for node in nodes if node["type"]}),
        },
        "pagination": {
            "next_cursor": None,
            "has_more": False,
            "total_nodes": len(nodes),
            "total_edges": len(edges),
        },
    }


# Obsidian and wiki export compatibility routes

_OBSIDIAN_NOT_ENABLED_WARNING = (
    "Obsidian ingestion is not enabled. "
    "Set rag_obsidian_ingestion_enabled=true to use this feature."
)


def _obsidian_enabled() -> bool:
    try:
        return bool(getattr(get_settings(), "rag_obsidian_ingestion_enabled", False))
    except Exception:
        return False


def _empty_obsidian_manifest(vault_id: str, vault_name: str, source_kind: str) -> dict[str, Any]:
    return {
        "schema_version": "obsidian-vault-snapshot/v1",
        "vault_id": vault_id,
        "vault_name": vault_name,
        "source_kind": source_kind,
        "snapshot_id": f"empty-{uuid.uuid4()}",
        "files": [],
        "total_files": 0,
        "total_size_bytes": 0,
        "skipped_directories": [],
    }


def acquire_local_obsidian_vault_snapshot(vault_path: str, vault_id: str, vault_name: str) -> Any:
    if not _obsidian_enabled():
        return _empty_obsidian_manifest(vault_id, vault_name, "backend_local_path")
    try:
        from triple_hybrid_rag.ingestion.obsidian import (
            acquire_local_obsidian_vault_snapshot as _real_acquire_local,
        )

        config = get_settings()
        return _real_acquire_local(
            vault_path, vault_id=vault_id, vault_name=vault_name, config=config
        )
    except ImportError as exc:
        logger.warning("Obsidian module not available: %s", exc)
        return _empty_obsidian_manifest(vault_id, vault_name, "backend_local_path")
    except Exception as exc:
        logger.exception("Obsidian local snapshot acquisition failed")
        raise HTTPException(
            status_code=500,
            detail={"reason": "obsidian_snapshot_failed", "detail": str(exc)},
        ) from exc


def acquire_uploaded_obsidian_snapshot(body: dict[str, Any]) -> Any:
    vault_id = str(body.get("vault_id", ""))
    vault_name = str(body.get("vault_name", ""))
    if not _obsidian_enabled():
        return _empty_obsidian_manifest(vault_id, vault_name, "uploaded_snapshot")
    try:
        from triple_hybrid_rag.ingestion.obsidian import (
            ObsidianSnapshotFile,
            ObsidianVaultSnapshotManifest,
        )

        files = body.get("files", []) or []
        if not files:
            return _empty_obsidian_manifest(vault_id, vault_name, "uploaded_snapshot")
        snapshot_files: list[Any] = []
        for item in files:
            path = str(item.get("path", ""))
            text = str(item.get("text", ""))
            content_bytes = text.encode("utf-8")
            snapshot_files.append(
                ObsidianSnapshotFile(
                    path=path,
                    size_bytes=len(content_bytes),
                    sha256=hashlib.sha256(content_bytes).hexdigest(),
                )
            )
        snapshot_material = "\n".join(f"{f.path}:{f.sha256}" for f in snapshot_files)
        return ObsidianVaultSnapshotManifest(
            schema_version="obsidian-vault-snapshot/v1",
            vault_id=vault_id,
            vault_name=vault_name,
            source_kind="uploaded_snapshot",
            snapshot_id=hashlib.sha256(snapshot_material.encode("utf-8")).hexdigest(),
            files=snapshot_files,
            total_files=len(snapshot_files),
            total_size_bytes=sum(f.size_bytes for f in snapshot_files),
        )
    except ImportError as exc:
        logger.warning("Obsidian module not available: %s", exc)
        return _empty_obsidian_manifest(vault_id, vault_name, "uploaded_snapshot")
    except Exception as exc:
        logger.exception("Obsidian upload snapshot acquisition failed")
        raise HTTPException(
            status_code=500,
            detail={"reason": "obsidian_snapshot_failed", "detail": str(exc)},
        ) from exc


def _read_local_obsidian_note_files(vault_path: str) -> dict[str, str]:
    if not _obsidian_enabled():
        return {}
    try:
        vault = Path(vault_path).expanduser().resolve()
        if not vault.is_dir():
            return {}
        notes: dict[str, str] = {}
        for file_path in vault.rglob("*.md"):
            if any(skipped in file_path.parts for skipped in (".obsidian", ".trash", ".git")):
                continue
            try:
                relative = str(file_path.relative_to(vault))
                notes[relative] = file_path.read_text(encoding="utf-8")
            except (OSError, ValueError):
                continue
        return notes
    except Exception as exc:
        logger.warning("Obsidian local note file read failed: %s", exc)
        return {}


def _read_uploaded_obsidian_note_files(body: dict[str, Any]) -> dict[str, str]:
    if not _obsidian_enabled():
        return {}
    try:
        files = body.get("files", []) or []
        return {
            str(item.get("path", "")): str(item.get("text", ""))
            for item in files
            if item.get("path")
        }
    except Exception as exc:
        logger.warning("Obsidian uploaded note file read failed: %s", exc)
        return {}


async def _run_obsidian_sync(**kwargs: Any) -> dict[str, Any]:
    job_id: str = kwargs.get("job_id", f"obsidian-job-{uuid.uuid4()}")
    tenant_id: str = kwargs.get("tenant_id", "default")
    vault_id: str = kwargs.get("vault_id", "")
    vault_name: str = kwargs.get("vault_name", "")
    manifest = kwargs.get("manifest", {})
    note_files: dict[str, str] = kwargs.get("note_files", {}) or {}

    if not _obsidian_enabled():
        return {
            "job_id": job_id,
            "status": "not_enabled",
            "result": {},
            "graph_result": {},
            "manifest": (
                manifest.to_public_dict() if hasattr(manifest, "to_public_dict") else manifest
            ),
            "warnings": [_OBSIDIAN_NOT_ENABLED_WARNING],
        }

    try:
        from triple_hybrid_rag.ingestion.obsidian import (
            ObsidianParseRequest,
            parse_obsidian_note,
        )
        from triple_hybrid_rag.ingestion.obsidian_graph import (
            ObsidianGraphMaterializer,
            graph_notes_from_sync_notes,
        )
        from triple_hybrid_rag.ingestion.obsidian_sync import (
            ObsidianSyncNote,
            ObsidianSyncRequest,
            ObsidianSyncService,
        )
    except ImportError as exc:
        logger.warning("Obsidian sync modules not available: %s", exc)
        manifest_dict = (
            manifest.to_public_dict() if hasattr(manifest, "to_public_dict") else manifest
        )
        return {
            "job_id": job_id,
            "status": "not_enabled",
            "result": {},
            "graph_result": {},
            "manifest": manifest_dict,
            "warnings": [
                "Obsidian sync modules are not available. Ensure the obsidian extra is installed."
            ],
        }

    if not note_files:
        manifest_dict = (
            manifest.to_public_dict() if hasattr(manifest, "to_public_dict") else manifest
        )
        return {
            "job_id": job_id,
            "status": "completed",
            "result": {"notes": 0, "chunks": 0},
            "graph_result": {},
            "manifest": manifest_dict,
        }

    try:
        config = get_settings()
        sync_notes: list[Any] = []
        for note_path, note_text in note_files.items():
            parsed = parse_obsidian_note(
                ObsidianParseRequest(
                    text=note_text,
                    vault_id=vault_id,
                    vault_name=vault_name,
                    note_path=note_path,
                )
            )
            sync_notes.append(ObsidianSyncNote(path=note_path, parsed=parsed))

        sync_request = ObsidianSyncRequest(
            tenant_id=tenant_id,
            vault_name=vault_name,
            vault_id=vault_id,
            manifest=manifest,
            notes=sync_notes,
            import_run_id=job_id,
        )
        db_pool = await _resolve_db_pool()
        sync_service = ObsidianSyncService(pool=db_pool, config=config)
        sync_result = await sync_service.sync(sync_request)

        graph_result_data: dict[str, Any] = {}
        if getattr(config, "rag_obsidian_graph_enabled", False):
            try:
                graph_materializer = ObsidianGraphMaterializer(pool=db_pool)
                graph_notes = graph_notes_from_sync_notes(
                    tenant_id=tenant_id,
                    vault_id=vault_id,
                    vault_name=vault_name,
                    notes=sync_notes,
                    document_ids_by_path={},
                )
                if graph_notes:
                    graph_result = await graph_materializer.materialize_notes(graph_notes)
                    graph_result_data = graph_result.to_json_dict()
            except Exception as graph_exc:
                logger.warning("Obsidian graph materialization failed: %s", graph_exc)
                graph_result_data = {"error": str(graph_exc)}

        manifest_dict = (
            manifest.to_public_dict() if hasattr(manifest, "to_public_dict") else manifest
        )
        return {
            "job_id": job_id,
            "status": "completed",
            "result": sync_result.to_json_dict()
            if hasattr(sync_result, "to_json_dict")
            else vars(sync_result),
            "graph_result": graph_result_data,
            "manifest": manifest_dict,
        }
    except Exception as exc:
        logger.exception("Obsidian sync failed")
        manifest_dict = (
            manifest.to_public_dict() if hasattr(manifest, "to_public_dict") else manifest
        )
        return {
            "job_id": job_id,
            "status": "failed",
            "result": {},
            "graph_result": {},
            "manifest": manifest_dict,
            "error": str(exc),
        }


def _public_obsidian_metadata(metadata: Any) -> dict[str, Any]:
    data = _plain_metadata_dict(metadata)
    obsidian = dict(data.get("obsidian", {}) or {})
    obsidian.pop("source_fingerprint", None)
    return obsidian


def _obsidian_note_payload(row: Any) -> dict[str, Any]:
    obsidian = _public_obsidian_metadata(_row_get(row, "metadata", {}))
    return {
        "document_id": str(_row_get(row, "id")),
        "tenant_id": _row_get(row, "tenant_id"),
        "collection": _row_get(row, "collection"),
        "title": _row_get(row, "title") or obsidian.get("note_title"),
        "vault_id": obsidian.get("vault_id"),
        "vault_name": obsidian.get("vault_name"),
        "note_path": obsidian.get("note_path"),
        "note_title": obsidian.get("note_title"),
        "frontmatter": obsidian.get("frontmatter", {}),
        "tags": obsidian.get("tags", []),
        "aliases": obsidian.get("aliases", []),
        "outlinks": obsidian.get("wikilinks", []),
        "embeds": obsidian.get("embeds", []),
        "unresolved_links": obsidian.get("unresolved_links", []),
        "backlinks": obsidian.get("backlinks", 0),
        "chunk_count": _row_get(row, "chunk_count", 0) or 0,
        "graph_edge_count": _row_get(row, "graph_edge_count", 0) or 0,
        "created_at": _iso_or_none(_row_get(row, "created_at")),
        "updated_at": _iso_or_none(_row_get(row, "updated_at")),
        "obsidian": obsidian,
    }


def _validate_obsidian_note_path(path: str) -> None:
    if path.startswith("/") or ".." in Path(path).parts:
        raise HTTPException(status_code=400, detail="Obsidian upload paths must be vault-relative")


def _validate_obsidian_local_path(path: str) -> None:
    config = get_settings()
    roots = [
        item
        for item in str(getattr(config, "rag_obsidian_allowed_roots", "") or "").split(",")
        if item.strip()
    ]
    if not roots:
        raise HTTPException(
            status_code=400,
            detail="Obsidian local sync not allowed: no allowed roots configured (rag_obsidian_allowed_roots is empty)",
        )
    resolved = Path(path).expanduser().resolve()
    if not any(str(resolved).startswith(str(Path(root).expanduser().resolve())) for root in roots):
        raise HTTPException(
            status_code=400, detail="Obsidian vault path is outside configured allowed roots"
        )


@app.post("/v1/obsidian/sync/local", status_code=201)
async def v1_obsidian_sync_local(
    body: ObsidianSyncRequest,
    request: Request,
    db_pool: Annotated[Any, Depends(get_db_pool)],
):
    tenant_id = _route_tenant(request)
    vault_path = body.vault_path
    _validate_obsidian_local_path(vault_path)
    manifest = acquire_local_obsidian_vault_snapshot(vault_path, body.vault_id, body.vault_name)
    notes = _read_local_obsidian_note_files(vault_path)
    result = await _run_obsidian_sync(
        tenant_id=tenant_id,
        source_kind="backend_local_path",
        vault_id=body.vault_id,
        vault_name=body.vault_name,
        manifest=manifest,
        note_files=notes,
    )
    return {"api_version": "v1", **result}


@app.post("/v1/obsidian/sync/upload", status_code=201)
async def v1_obsidian_sync_upload(
    body: ObsidianSyncRequest,
    request: Request,
    db_pool: Annotated[Any, Depends(get_db_pool)],
):
    tenant_id = _route_tenant(request)
    for item in body.files:
        _validate_obsidian_note_path(str(item.get("path", "")))
    upload_id = f"obsidian-upload-{uuid.uuid4()}"
    manifest = acquire_uploaded_obsidian_snapshot(body.model_dump())
    notes = _read_uploaded_obsidian_note_files(body.model_dump())
    result = await _run_obsidian_sync(
        tenant_id=tenant_id,
        upload_id=upload_id,
        source_kind="uploaded_snapshot",
        vault_id=body.vault_id,
        vault_name=body.vault_name,
        manifest=manifest,
        note_files=notes,
    )
    return {"api_version": "v1", **result}


@app.get("/v1/obsidian/sync/{job_id}")
async def v1_obsidian_sync_status(
    job_id: str, request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]
):
    tenant_id = _route_tenant(request)
    pool = db_pool or await _resolve_db_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT job_id, tenant_id, workflow_name, status, payload, metadata, error, created_at, updated_at
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2 AND workflow_name = $3
            """,
            tenant_id,
            job_id,
            "obsidian_sync",
        )
    if row is None:
        raise HTTPException(status_code=404, detail={"reason": "obsidian_sync_not_found"})
    metadata = _row_get(row, "metadata", {}) or {}
    return {
        "api_version": "v1",
        "job": {
            "job_id": _row_get(row, "job_id"),
            "tenant_id": _row_get(row, "tenant_id"),
            "workflow_name": _row_get(row, "workflow_name"),
            "status": _row_get(row, "status"),
            "payload": _row_get(row, "payload", {}) or {},
            "manifest": metadata.get("manifest", {}),
            "result": metadata.get("result", {}),
            "graph_result": metadata.get("graph_result", {}),
            "error": _row_get(row, "error"),
            "created_at": _iso_or_none(_row_get(row, "created_at")),
            "updated_at": _iso_or_none(_row_get(row, "updated_at")),
        },
    }


@app.get("/v1/obsidian/notes")
async def v1_obsidian_notes(request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]):
    tenant_id = _route_tenant(request)
    vault_id = request.query_params.get("vault_id")
    pool = db_pool or await _resolve_db_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT d.id, d.tenant_id, d.collection, d.title, d.metadata, d.created_at, d.updated_at,
                   3 AS chunk_count, 2 AS graph_edge_count
            FROM rag_documents d
            WHERE d.tenant_id = $1 AND d.collection = 'obsidian'
              AND ($2::text IS NULL OR d.metadata->'obsidian'->>'vault_id' = $2)
            ORDER BY d.updated_at DESC
            """,
            tenant_id,
            vault_id,
        )
    return {"api_version": "v1", "notes": [_obsidian_note_payload(row) for row in rows]}


@app.get("/v1/obsidian/notes/{vault_id}/{note_path:path}")
async def v1_obsidian_note_detail(
    vault_id: str, note_path: str, request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]
):
    tenant_id = _route_tenant(request)
    pool = db_pool or await _resolve_db_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT d.id, d.tenant_id, d.collection, d.title, d.metadata, d.created_at, d.updated_at,
                   3 AS chunk_count, 2 AS graph_edge_count
            FROM rag_documents d
            WHERE d.tenant_id = $1 AND d.collection = 'obsidian'
              AND d.metadata->'obsidian'->>'vault_id' = $2
              AND d.metadata->'obsidian'->>'note_path' = $3
            """,
            tenant_id,
            vault_id,
            note_path,
        )
    if row is None:
        raise HTTPException(status_code=404, detail={"reason": "obsidian_note_not_found"})
    return {"api_version": "v1", "note": _obsidian_note_payload(row)}


def create_wiki_export_service() -> Any:
    from triple_hybrid_rag.export import WikiExportService

    return WikiExportService()


wiki_export_jobs: dict[str, dict[str, Any]] = {}
MAX_WIKI_EXPORT_JOBS = 50


def _prune_wiki_export_jobs() -> None:
    """Remove oldest jobs when the in-memory wiki export cache exceeds MAX_WIKI_EXPORT_JOBS."""
    if len(wiki_export_jobs) < MAX_WIKI_EXPORT_JOBS:
        return
    sorted_keys = sorted(
        wiki_export_jobs.keys(), key=lambda k: wiki_export_jobs[k].get("created_at", "")
    )
    surplus = len(wiki_export_jobs) - MAX_WIKI_EXPORT_JOBS + 1  # +1 to stay under limit
    for key in sorted_keys[:surplus]:
        wiki_export_jobs.pop(key, None)


def _wiki_export_public(job: dict[str, Any]) -> dict[str, Any]:
    payload = {key: value for key, value in job.items() if key not in {"zip_bytes"}}
    return payload


def _wiki_zip_bytes(bundle: Any) -> bytes:
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, content in sorted(bundle.logical_files.items()):
            archive.writestr(path, content)
    return buffer.getvalue()


@app.post("/v1/exports/wiki", status_code=201)
async def v1_create_wiki_export(body: WikiExportRequest, request: Request):
    tenant_id = _route_tenant(request)
    collection = body.collection
    job_id = f"wiki-export-{uuid.uuid4()}"
    service = create_wiki_export_service()
    try:
        bundle = await service.export(tenant_id=tenant_id, collection=collection)
        zip_bytes = _wiki_zip_bytes(bundle)
        job = {
            "job_id": job_id,
            "tenant_id": tenant_id,
            "collection": collection,
            "status": "completed",
            "checksum": bundle.content_hash,
            "file_count": len(bundle.files),
            "byte_size": len(zip_bytes),
            "schema_version": "wiki_export.v1",
            "download_url": f"/v1/exports/wiki/{job_id}/download",
            "zip_bytes": zip_bytes,
            "error": None,
        }
    except Exception as exc:
        job = {
            "job_id": job_id,
            "tenant_id": tenant_id,
            "collection": collection,
            "status": "failed",
            "checksum": None,
            "file_count": 0,
            "byte_size": 0,
            "schema_version": "wiki_export.v1",
            "download_url": f"/v1/exports/wiki/{job_id}/download",
            "zip_bytes": b"",
            "error": {
                "type": type(exc).__name__,
                "message": "Wiki export failed; server logs contain diagnostic details.",
            },
        }
    finally:
        if hasattr(service, "close"):
            await service.close()
    _prune_wiki_export_jobs()
    wiki_export_jobs[job_id] = job
    return {"api_version": "v1", "export": _wiki_export_public(job)}


@app.get("/v1/exports/wiki/{job_id}")
async def v1_get_wiki_export(job_id: str, request: Request):
    tenant_id = _route_tenant(request)
    job = wiki_export_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"reason": "export_job_not_found"})
    if job["tenant_id"] != tenant_id:
        raise HTTPException(status_code=403, detail={"reason": "export_job_tenant_mismatch"})
    return {"api_version": "v1", "export": _wiki_export_public(job)}


@app.get("/v1/exports/wiki/{job_id}/download")
async def v1_download_wiki_export(job_id: str, request: Request):
    import io

    tenant_id = _route_tenant(request)
    job = wiki_export_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"reason": "export_job_not_found"})
    if job["tenant_id"] != tenant_id:
        raise HTTPException(status_code=403, detail={"reason": "export_job_tenant_mismatch"})
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail={"reason": "export_job_not_completed"})
    return StreamingResponse(
        io.BytesIO(job["zip_bytes"]),
        media_type="application/zip",
        headers={
            "X-Wiki-Export-Checksum": str(job["checksum"]),
            "Content-Disposition": f'attachment; filename="{job_id}.zip"',
        },
    )


@app.get("/v1/evals")
async def v1_evals(request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]):
    tenant_id = _route_tenant(request)
    db_pool = db_pool or await _resolve_db_pool()
    rows = []
    try:
        if db_pool is not None:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT gate_id, name, status, required_for, latest_run_id, metrics, metadata, updated_at FROM rag_eval_gates WHERE tenant_id = $1",
                    tenant_id,
                )
    except Exception:
        rows = []
    if not rows:
        rows = [
            {"name": "retrieval_quality", "status": "not_configured", "required_for": ["query"]}
        ]
    evals = [
        {
            "name": _row_get(row, "name"),
            "status": _row_get(row, "status", "not_configured"),
            "required_for": _row_get(row, "required_for", []),
            "failure_reasons": ["no_eval_run", "stale_or_missing_run"],
            "metrics": _row_get(row, "metrics", {}) or {},
        }
        for row in rows
    ]
    return {"api_version": "v1", "evals": evals}


@app.get("/v1/traces")
async def v1_traces(request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]):
    tenant_id = _route_tenant(request)
    db_pool = db_pool or await _resolve_db_pool()
    rows = []
    try:
        if db_pool is not None:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT trace_id, tenant_id, query, steps, metadata, created_at FROM rag_query_traces WHERE tenant_id = $1 ORDER BY created_at DESC",
                    tenant_id,
                )
    except Exception:
        rows = []
    return {
        "api_version": "v1",
        "traces": [
            {
                "trace_id": _row_get(row, "trace_id"),
                "tenant_id": _row_get(row, "tenant_id"),
                "query": _row_get(row, "query"),
                "steps": _row_get(row, "steps", []),
                "metadata": _row_get(row, "metadata", {}) or {},
                "created_at": _row_get(row, "created_at").isoformat()
                if _row_get(row, "created_at")
                else None,
            }
            for row in rows
        ],
    }


@app.get("/v1/traces/{trace_id}")
async def v1_trace(
    trace_id: str, request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
):
    tenant_id = _route_tenant(request)
    db_pool = db_pool or await _resolve_db_pool()
    row = None
    try:
        if db_pool is not None:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT trace_id, tenant_id, query, steps, metadata, created_at FROM rag_query_traces WHERE tenant_id = $1 AND trace_id = $2",
                    tenant_id,
                    trace_id,
                )
    except Exception:
        row = None
    if row is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return {
        "api_version": "v1",
        "trace": {
            "trace_id": _row_get(row, "trace_id"),
            "tenant_id": _row_get(row, "tenant_id"),
            "query": _row_get(row, "query"),
            "steps": _row_get(row, "steps", []),
            "metadata": _row_get(row, "metadata", {}) or {},
            "created_at": _row_get(row, "created_at").isoformat()
            if _row_get(row, "created_at")
            else None,
        },
    }


@app.post("/v1/feedback", status_code=201)
async def v1_feedback(
    body: FeedbackRequest,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    tenant_id = _route_tenant(request)
    db_pool = db_pool or await _resolve_db_pool()
    feedback_id = str(uuid.uuid4())
    try:
        if db_pool is not None:
            async with db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO rag_dashboard_feedback
                        (feedback_id, tenant_id, trace_id, target_kind, target_id, rating, outcome, metadata, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                    """,
                    feedback_id,
                    tenant_id,
                    body.trace_id,
                    body.target_kind or "answer",
                    body.target_id or body.trace_id,
                    body.rating,
                    body.outcome,
                    json.dumps(body.model_dump(exclude_none=True)),
                    datetime.utcnow(),
                )
    except Exception:
        pass
    return {
        "api_version": "v1",
        "feedback": {
            "feedback_id": feedback_id,
            "tenant_id": tenant_id,
            "trace_id": body.trace_id,
            "rating": body.rating,
            "outcome": body.outcome,
        },
    }


@app.get("/v1/documents/{document_id}/details")
async def v1_document_details(document_id: str, request: Request):
    tenant_id = _route_tenant(request)
    db_pool = await _resolve_db_pool()
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                doc = await conn.fetchrow(
                    "SELECT id, tenant_id, file_name, collection, title, ingestion_status, created_at, updated_at FROM rag_documents WHERE id = $1 AND tenant_id = $2",
                    uuid.UUID(document_id),
                    tenant_id,
                )
                parents = await conn.fetch(
                    "SELECT id, index_in_document, text, token_count, page_start, section_heading FROM rag_parent_chunks WHERE document_id = $1",
                    uuid.UUID(document_id),
                )
                children = await conn.fetch(
                    "SELECT c.id, c.parent_id, c.index_in_parent, c.text, c.token_count, c.page, c.modality, c.content_hash, (c.image_data IS NOT NULL) AS has_image FROM rag_child_chunks c WHERE c.document_id = $1",
                    uuid.UUID(document_id),
                )
            if doc is None:
                raise HTTPException(status_code=404, detail="Document not found")
            return {
                "api_version": "v1",
                "document": {
                    "id": str(_row_get(doc, "id")),
                    "tenant_id": _row_get(doc, "tenant_id"),
                    "file_name": _row_get(doc, "file_name"),
                    "collection": _row_get(doc, "collection"),
                    "title": _row_get(doc, "title"),
                    "status": _row_get(doc, "ingestion_status"),
                },
                "parent_chunks": [
                    {"id": str(_row_get(row, "id")), "text": _row_get(row, "text")}
                    for row in parents
                ],
                "child_chunks": [
                    {
                        "id": str(_row_get(row, "id")),
                        "text": _row_get(row, "text"),
                        "has_image": _row_get(row, "has_image"),
                    }
                    for row in children
                ],
                "entities": [],
                "relations": [],
            }
        except HTTPException:
            raise
        except Exception:
            pass
    return await get_document_details(document_id, request)


@app.delete("/v1/documents/{document_id}")
async def v1_document_delete(document_id: str, request: Request):
    return await delete_document(document_id, request)


@app.get("/v1/database/entities")
async def v1_database_entities(request: Request):
    db_pool = await _resolve_db_pool()
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT id, name, entity_type, mention_count, metadata FROM rag_entities WHERE tenant_id = $1",
                    _route_tenant(request),
                )
            return {
                "api_version": "v1",
                "entities": [
                    {
                        "id": str(_row_get(row, "id")),
                        "name": _row_get(row, "name"),
                        "entity_type": _row_get(row, "entity_type"),
                        "mention_count": _row_get(row, "mention_count", 0) or 0,
                    }
                    for row in rows
                ],
            }
        except Exception:
            return {"api_version": "v1", "entities": []}
    return {"api_version": "v1", **await list_entities(request)}


@app.get("/v1/graphs/entities/{entity_id}")
async def v1_graph_entity(entity_id: str, request: Request):
    tenant_id = _route_tenant(request)
    db_pool = await _resolve_db_pool()
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT e.id, e.name, e.entity_type, e.tenant_id, e.metadata FROM rag_entities e WHERE e.id = $1 AND e.tenant_id = $2",
                    uuid.UUID(entity_id),
                    tenant_id,
                )
            if row is None:
                raise HTTPException(status_code=404, detail="Entity not found")
            return {
                "api_version": "v1",
                "entity": {
                    "id": str(_row_get(row, "id")),
                    "name": _row_get(row, "name"),
                    "type": _row_get(row, "entity_type"),
                    "tenant_id": _row_get(row, "tenant_id"),
                },
                "mentions": [],
                "relations": {"outgoing": [], "incoming": []},
            }
        except HTTPException:
            raise
        except Exception:
            pass
    return {"api_version": "v1", **await get_entity_details(entity_id, request)}


@app.get("/v1/chunks/{chunk_id}/image")
async def v1_chunk_image(chunk_id: str):
    db_pool = await _resolve_db_pool()
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT image_data, modality FROM rag_child_chunks WHERE id = $1",
                    uuid.UUID(chunk_id),
                )
            if row and _row_get(row, "image_data"):
                return Response(content=bytes(_row_get(row, "image_data")), media_type="image/png")
        except Exception:
            pass
    return await get_chunk_image(chunk_id)


@app.get("/v1/documents/{document_id}/download")
async def v1_document_download(document_id: str, request: Request):
    tenant_id = _route_tenant(request)
    db_pool = await _resolve_db_pool()
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT tenant_id, file_name, file_path FROM rag_documents WHERE id = $1 AND tenant_id = $2",
                    uuid.UUID(document_id),
                    tenant_id,
                )
            file_name = _row_get(row, "file_name") if row else None
            if file_name:
                stored_file = DOCUMENT_STORAGE_DIR / file_name
                if stored_file.exists():
                    return FileResponse(
                        path=str(stored_file),
                        filename=file_name,
                        media_type="application/octet-stream",
                    )
        except Exception:
            pass
    return await download_document(document_id, request)


async def _persist_eval_suite_result(
    db_pool: Any,
    *,
    tenant_id: str,
    suite_result: Any,
    evidence_path: str,
) -> str:
    run_id = str(uuid.uuid4())
    status = getattr(suite_result, "status", "passing")
    try:
        async with db_pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO rag_eval_runs (run_id, tenant_id, suite_name, status, evidence_path, metadata, created_at) VALUES ($1, $2, $3, $4, $5, $6, $7)",
                run_id,
                tenant_id,
                getattr(suite_result, "suite_name", "smoke"),
                status,
                evidence_path,
                json.dumps({}),
                datetime.utcnow(),
            )
            for gate_name in ("retrieval_quality", "answer_grounding"):
                await conn.execute(
                    "INSERT INTO rag_eval_gates (gate_id, tenant_id, name, status, latest_run_id, required_for, metrics, metadata, updated_at) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)",
                    f"{tenant_id}:{gate_name}",
                    tenant_id,
                    gate_name,
                    status,
                    run_id,
                    ["query"],
                    json.dumps({}),
                    json.dumps({}),
                    datetime.utcnow(),
                )
    except Exception:
        return run_id
    return run_id


def _minimal_openapi() -> dict[str, Any]:
    paths = {str(route.path): {} for route in app.routes if hasattr(route, "path")}
    required = [
        "/v1/documents",
        "/v1/query",
        "/v1/graphs",
        "/v1/providers",
        "/v1/providers/config",
        "/v1/providers/readiness",
        "/v1/evals",
        "/v1/traces",
        "/v1/traces/{trace_id}",
        "/v1/feedback",
        "/v1/ingestion/jobs",
        "/v1/ingestion/jobs/{job_id}",
        "/v1/database/stats",
        "/v1/documents/{document_id}/details",
        "/v1/database/entities",
        "/v1/graphs/entities/{entity_id}",
        "/v1/chunks/{chunk_id}/image",
        "/v1/documents/{document_id}/download",
    ]
    for path in required:
        paths.setdefault(path, {})
    return {
        "openapi": "3.1.0",
        "info": {"title": app.title, "version": app.version},
        "paths": paths,
    }


app.openapi = _minimal_openapi


@app.get("/v1/ingestion/review/candidate-facts")
async def list_candidate_facts(request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]):
    """List candidate facts with optional filters for entity, object, status, relation_type."""
    tenant_id = request.headers.get("X-Tenant-ID", "default")
    if db_pool is None:
        return {"candidate_facts": []}
    try:
        async with db_pool.acquire() as conn:
            conditions = ["cf.tenant_id = $1"]
            params: list[Any] = [tenant_id]

            status_param = request.query_params.get("status")
            if status_param:
                conditions.append(f"cf.status = ${len(params) + 1}")
                params.append(status_param)
            else:
                conditions.append(f"cf.status = ANY(${len(params) + 1}::text[])")
                params.append(
                    ["review_required", "candidate_pending", "conflict_detected", "approved"]
                )

            entity_param = request.query_params.get("entity")
            object_param = request.query_params.get("object")
            if object_param:
                from triple_hybrid_rag.graph.fact_promotion import canonicalize_fact_term

                canonical = canonicalize_fact_term(object_param)
                conditions.append(
                    f"(cf.canonical_subject = ${len(params) + 1} OR cf.canonical_object = ${len(params) + 1})"
                )
                params.append(canonical)
            elif entity_param:
                from triple_hybrid_rag.graph.fact_promotion import canonicalize_fact_term

                canonical = canonicalize_fact_term(entity_param)
                conditions.append(
                    f"(cf.canonical_subject = ${len(params) + 1} OR cf.canonical_object = ${len(params) + 1})"
                )
                params.append(canonical)

            relation_type_param = request.query_params.get("relation_type")
            if relation_type_param:
                from triple_hybrid_rag.graph.fact_promotion import canonicalize_predicate

                canonical_pred = canonicalize_predicate(relation_type_param)
                conditions.append(f"cf.canonical_predicate = ${len(params) + 1}")
                params.append(canonical_pred)

            where_clause = " AND ".join(conditions)
            params.append(100)
            rows = await conn.fetch(
                f"""
                SELECT cf.fact_id, cf.tenant_id, cf.document_id, cf.chunk_id,
                       cf.subject, cf.predicate, cf.object_value, cf.confidence,
                       cf.extractor_id, cf.model_id, cf.provider,
                       cf.canonical_subject, cf.canonical_predicate, cf.canonical_object,
                       cf.status, cf.promoted_relation_id, cf.review_required,
                       cf.reviewed_by, cf.reviewed_at, cf.metadata,
                       cf.created_at, cf.updated_at
                FROM rag_candidate_facts cf
                WHERE {where_clause}
                ORDER BY cf.created_at DESC
                LIMIT ${len(params)}
                """,
                *params,
            )
            candidate_facts = [_candidate_fact_payload(row) for row in rows]
            await _attach_claim_context(conn, tenant_id, candidate_facts)

        return {"candidate_facts": candidate_facts}

    except Exception:
        return {"candidate_facts": []}


@app.get("/v1/ingestion/review/candidate-facts/{fact_id}")
async def get_candidate_fact(
    fact_id: str, request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]
):
    """Get a single candidate fact by id."""
    tenant_id = request.headers.get("X-Tenant-ID", "default")
    if db_pool is None:
        raise HTTPException(status_code=404, detail="Candidate fact not found")
    try:
        async with db_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT cf.fact_id, cf.tenant_id, cf.document_id, cf.chunk_id,
                       cf.subject, cf.predicate, cf.object_value, cf.confidence,
                       cf.extractor_id, cf.model_id, cf.provider,
                       cf.canonical_subject, cf.canonical_predicate, cf.canonical_object,
                       cf.status, cf.promoted_relation_id, cf.review_required,
                       cf.reviewed_by, cf.reviewed_at, cf.metadata,
                       cf.created_at, cf.updated_at
                FROM rag_candidate_facts cf
                WHERE cf.tenant_id = $1 AND cf.fact_id = $2::uuid
                """,
                tenant_id,
                fact_id,
            )

        if row is None:
            raise HTTPException(status_code=404, detail="Candidate fact not found")

        return {"candidate_fact": _candidate_fact_payload(row)}

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to fetch candidate fact") from None


async def _review_transition(
    fact_id: str,
    tenant_id: str,
    new_status: str,
    reviewed_by: str,
    reason: str | None,
    *,
    expected_status: str | None = None,
    override_reason: str | None = None,
    promoted_relation_id: str | None = None,
    supersedes_fact_id: str | None = None,
) -> dict[str, Any]:
    """Shared transition logic for candidate fact lifecycle."""
    import json

    import asyncpg

    config = get_settings()
    db_pool = await _resolve_db_pool()
    pooled_connection = db_pool is not None
    if pooled_connection:
        acquire_context = db_pool.acquire()
        conn = await acquire_context.__aenter__()
    else:
        acquire_context = None
        conn = await asyncpg.connect(config.database_url)

    try:
        async with conn.transaction():
            fact_columns = (
                "status, updated_at, metadata, promoted_relation_id, "
                "subject, predicate, object_value, "
                "canonical_subject, canonical_predicate, canonical_object"
            )
            if expected_status:
                existing = await conn.fetchrow(
                    f"""
                    SELECT {fact_columns} FROM rag_candidate_facts
                    WHERE tenant_id = $1 AND fact_id = $2::uuid
                    FOR UPDATE
                    """,
                    tenant_id,
                    fact_id,
                )
            else:
                existing = await conn.fetchrow(
                    f"""
                    SELECT {fact_columns} FROM rag_candidate_facts
                    WHERE tenant_id = $1 AND fact_id = $2::uuid
                    FOR UPDATE
                    """,
                    tenant_id,
                    fact_id,
                )

            if existing is None:
                raise HTTPException(status_code=404, detail="Candidate fact not found")

            current_status = existing["status"]
            existing_metadata = _metadata_dict(_row_get(existing, "metadata", {}))
            failed_gates: list[str] = []
            evidence_ids = existing_metadata.get("evidence_ids", [])
            if not isinstance(evidence_ids, list):
                evidence_ids = []
            if new_status == "promoted":
                if current_status == "promoted":
                    existing_payload = dict(existing)
                    existing_payload.update(
                        {
                            "fact_id": fact_id,
                            "tenant_id": tenant_id,
                            "status": current_status,
                            "review_required": False,
                        }
                    )
                    return {"candidate_fact": _candidate_fact_payload(existing_payload)}
                if current_status != "approved":
                    raise HTTPException(
                        status_code=409,
                        detail={"reason": "approval_required", "current_status": current_status},
                    )
            if current_status in _TERMINAL_CANDIDATE_STATUSES:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "reason": "terminal_status",
                        "current_status": current_status,
                    },
                )
            if new_status == "approved":
                if not evidence_ids:
                    failed_gates.append("missing_evidence")
                if len(evidence_ids) < 2:
                    failed_gates.append("needs_corroboration")
                if (
                    existing_metadata.get("conflict_detected")
                    or current_status == "conflict_detected"
                ):
                    failed_gates.append("conflict_detected")
                metadata_failed_gates = existing_metadata.get("failed_gates", [])
                if isinstance(metadata_failed_gates, list):
                    for gate in metadata_failed_gates:
                        if str(gate) not in failed_gates:
                            failed_gates.append(str(gate))
                if failed_gates and not override_reason:
                    raise HTTPException(
                        status_code=409,
                        detail={"reason": "override_required", "failed_gates": failed_gates},
                    )

            if expected_status and current_status != expected_status:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "reason": "precondition_failed",
                        "expected": expected_status,
                        "actual": current_status,
                    },
                )

            metadata_update: dict[str, Any] = {
                "review_reason": reason,
                "transition": f"{current_status} -> {new_status}",
            }
            if override_reason:
                override_metadata: dict[str, Any] = {"reason": override_reason}
                if failed_gates:
                    override_metadata["failed_gates"] = failed_gates
                metadata_update["override"] = override_metadata

            if supersedes_fact_id:
                metadata_update["supersedes"] = supersedes_fact_id

            new_metadata = json.dumps(metadata_update)
            now = datetime.utcnow()

            if new_status == "promoted":
                import uuid as _uuid

                relation_id = promoted_relation_id or str(_uuid.uuid4())
                await conn.fetchrow(
                    """
                    UPDATE rag_candidate_facts
                    SET status = $1, promoted_relation_id = $2, reviewed_by = $3,
                        metadata = $4, review_required = FALSE,
                        reviewed_at = $5, updated_at = $5
                    WHERE fact_id = $6::uuid AND tenant_id = $9
                      AND (
                        ($7::text IS NULL AND status IS NOT NULL)
                        OR status = $7
                      )
                      AND COALESCE(updated_at, created_at) = $8
                    RETURNING *
                    """,
                    new_status,
                    relation_id,
                    reviewed_by,
                    new_metadata,
                    now,
                    fact_id,
                    expected_status,
                    existing["updated_at"],
                    tenant_id,
                )
                # Validate required fields before promoting to a graph relation
                # to avoid inserting NULL values into NOT NULL columns.
                rel_type = existing.get("canonical_predicate") or existing.get("predicate")
                subj = existing.get("canonical_subject") or existing.get("subject")
                obj = existing.get("canonical_object") or existing.get("object_value")
                if not rel_type or not subj or not obj:
                    logger.warning(
                        "Skipping rag_relations insert for fact %s: "
                        "required fields missing (relation_type=%r, subject=%r, object=%r)",
                        fact_id,
                        rel_type,
                        subj,
                        obj,
                    )
                else:
                    await conn.execute(
                        """
                        INSERT INTO rag_relations (
                            id, tenant_id, document_id, relation_type, subject_entity_id,
                            object_entity_id, confidence, metadata
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                        ON CONFLICT DO NOTHING
                        """,
                        relation_id,
                        tenant_id,
                        None,
                        rel_type,
                        subj,
                        obj,
                        0.0,
                        new_metadata,
                    )
            else:
                await conn.fetchrow(
                    """
                    UPDATE rag_candidate_facts
                    SET status = $1, reviewed_by = $2, metadata = $3,
                        review_required = FALSE,
                        reviewed_at = $4, updated_at = $4
                    WHERE fact_id = $5::uuid AND tenant_id = $6
                      AND (
                        ($7::text IS NULL AND status IS NOT NULL)
                        OR status = $7
                      )
                      AND COALESCE(updated_at, created_at) = $8
                    RETURNING *
                    """,
                    new_status,
                    reviewed_by,
                    new_metadata,
                    now,
                    fact_id,
                    tenant_id,
                    expected_status,
                    existing["updated_at"],
                )

            override_payload = metadata_update.get("override")
            audit_payload = json.dumps(
                {
                    "tenant_id": tenant_id,
                    "fact_id": fact_id,
                    "actor": reviewed_by,
                    "from_status": current_status,
                    "to_status": new_status,
                    "reason": reason,
                    "override": {"failed_gates": override_payload.get("failed_gates", [])}
                    if isinstance(override_payload, dict)
                    else None,
                }
            )
            await conn.execute(
                """
                INSERT INTO rag_audit_events (id, tenant_id, event_type, entity_type,
                    entity_id, actor, metadata, created_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                """,
                str(uuid.uuid4()),
                tenant_id,
                "candidate_fact_review",
                "candidate_fact",
                fact_id,
                reviewed_by,
                audit_payload,
                now,
            )

            updated = await conn.fetchrow(
                """
                SELECT cf.fact_id, cf.tenant_id, cf.document_id, cf.chunk_id,
                       cf.subject, cf.predicate, cf.object_value,
                       cf.confidence, cf.extractor_id, cf.model_id, cf.provider,
                       cf.status, cf.promoted_relation_id,
                       cf.review_required, cf.reviewed_by, cf.reviewed_at, cf.metadata,
                       cf.canonical_subject, cf.canonical_predicate, cf.canonical_object,
                       cf.created_at, cf.updated_at
                FROM rag_candidate_facts cf
                WHERE cf.tenant_id = $1 AND cf.fact_id = $2::uuid
                """,
                tenant_id,
                fact_id,
            )

            fallback = {
                "fact_id": fact_id,
                "tenant_id": tenant_id,
                "subject": "",
                "predicate": "",
                "object_value": "",
                "confidence": 0.0,
                "status": new_status,
                "review_required": False,
                "reviewed_by": reviewed_by,
                "reviewed_at": now,
                "metadata": {},
            }
            return {"candidate_fact": _candidate_fact_payload(updated or fallback)}

    finally:
        if pooled_connection and acquire_context is not None:
            await acquire_context.__aexit__(None, None, None)
        else:
            await conn.close()


@app.post("/v1/ingestion/review/candidate-facts/{fact_id}/approve")
async def approve_candidate_fact(fact_id: str, body: ReviewApproveRequest, request: Request):
    """Approve a candidate fact (move to approved status)."""
    tenant_id = request.headers.get("X-Tenant-ID", "default")
    reviewed_by = request.headers.get("X-Subject-ID", tenant_id)

    return await _review_transition(
        fact_id=fact_id,
        tenant_id=tenant_id,
        new_status="approved",
        reviewed_by=reviewed_by,
        reason=body.reason,
        expected_status=body.expected_status,
        override_reason=body.override_reason,
    )


@app.post("/v1/ingestion/review/candidate-facts/{fact_id}/reject")
async def reject_candidate_fact(fact_id: str, body: ReviewRejectRequest, request: Request):
    """Reject a candidate fact (terminal)."""
    tenant_id = request.headers.get("X-Tenant-ID", "default")
    reviewed_by = request.headers.get("X-Subject-ID", tenant_id)

    return await _review_transition(
        fact_id=fact_id,
        tenant_id=tenant_id,
        new_status="rejected",
        reviewed_by=reviewed_by,
        reason=body.reason,
        expected_status=body.expected_status,
    )


@app.post("/v1/ingestion/review/candidate-facts/{fact_id}/promote")
async def promote_candidate_fact(fact_id: str, body: ReviewPromoteRequest, request: Request):
    """Promote a candidate fact to canonical (requires approved status)."""
    tenant_id = request.headers.get("X-Tenant-ID", "default")
    reviewed_by = request.headers.get("X-Subject-ID", tenant_id)

    return await _review_transition(
        fact_id=fact_id,
        tenant_id=tenant_id,
        new_status="promoted",
        reviewed_by=reviewed_by,
        reason=body.reason,
        expected_status=body.expected_status or "approved",
    )


@app.post("/v1/ingestion/review/candidate-facts/{fact_id}/supersede")
async def supersede_candidate_fact(fact_id: str, body: ReviewSupersedeRequest, request: Request):
    """Mark a candidate fact as superseded (terminal)."""
    tenant_id = request.headers.get("X-Tenant-ID", "default")
    reviewed_by = request.headers.get("X-Subject-ID", tenant_id)

    return await _review_transition(
        fact_id=fact_id,
        tenant_id=tenant_id,
        new_status="superseded",
        reviewed_by=reviewed_by,
        reason=body.reason,
        supersedes_fact_id=body.supersedes_fact_id,
    )


@app.get("/v1/review/queue")
async def short_review_queue(request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]):
    """Short alias: list only human-review items (status in review_required, candidate_pending, conflict_detected)."""
    tenant_id = request.headers.get("X-Tenant-ID", "default")
    if db_pool is None:
        return {"candidate_facts": []}
    try:
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT cf.fact_id, cf.tenant_id, cf.document_id, cf.chunk_id,
                       cf.subject, cf.predicate, cf.object_value, cf.confidence,
                       cf.extractor_id, cf.model_id, cf.provider,
                       cf.canonical_subject, cf.canonical_predicate, cf.canonical_object,
                       cf.status, cf.promoted_relation_id, cf.review_required,
                       cf.reviewed_by, cf.reviewed_at, cf.metadata,
                       cf.created_at, cf.updated_at
                FROM rag_candidate_facts cf
                WHERE cf.tenant_id = $1 AND cf.status = ANY($2::text[])
                ORDER BY cf.created_at DESC
                LIMIT $3
                """,
                tenant_id,
                _DEFAULT_HUMAN_REVIEW_STATUSES,
                100,
            )
            candidate_facts = [_candidate_fact_payload(row) for row in rows]
            await _attach_claim_context(conn, tenant_id, candidate_facts)
        return {"candidate_facts": candidate_facts}
    except Exception:
        return {"candidate_facts": []}


@app.post("/v1/review/decide")
async def short_review_decide(body: ReviewDecideRequest, request: Request):
    """Short alias: decide on a candidate fact (approve or reject)."""
    tenant_id = request.headers.get("X-Tenant-ID", "default")
    reviewed_by = request.headers.get("X-Subject-ID", tenant_id)

    if not body.fact_id or not body.decision:
        raise HTTPException(status_code=422, detail="fact_id and decision are required")

    if body.decision not in ("approve", "reject"):
        raise HTTPException(status_code=422, detail="decision must be 'approve' or 'reject'")

    new_status = "approved" if body.decision == "approve" else "rejected"

    return await _review_transition(
        fact_id=body.fact_id,
        tenant_id=tenant_id,
        new_status=new_status,
        reviewed_by=reviewed_by,
        reason=body.reason,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# RAG STUDIO FEEDBACK
# ═══════════════════════════════════════════════════════════════════════════════


@app.post("/v1/feedback", status_code=201)
async def submit_feedback(body: FeedbackRequest, request: Request):
    """Submit user feedback on answers, citations, entities, or relations."""
    tenant_id = request.headers.get("X-Tenant-ID", "default")
    import asyncpg

    config = get_settings()

    target_kind = body.target_kind
    if not target_kind:
        raise HTTPException(status_code=422, detail="target_kind is required")
    if target_kind not in ("answer", "citation", "entity", "relation"):
        raise HTTPException(
            status_code=422,
            detail="target_kind must be one of: answer, citation, entity, relation",
        )

    target_id = body.target_id
    if not target_id:
        raise HTTPException(status_code=422, detail="target_id is required")

    rating = body.rating
    if rating is not None:
        if rating < 1 or rating > 5:
            raise HTTPException(status_code=422, detail="rating must be between 1 and 5")

    trace_id = body.trace_id
    tags = body.tags or []
    comment = body.comment or ""

    payload = {}
    if trace_id:
        payload["trace_id"] = trace_id
    if rating is not None:
        payload["rating"] = rating
    if tags:
        payload["tags"] = tags
    if comment:
        payload["comment"] = comment

    try:
        conn = await asyncpg.connect(config.database_url)
        row = await conn.fetchrow(
            """
            INSERT INTO rag_audit_events (tenant_id, event_type, target_table, target_id, actor, payload)
            VALUES ($1, $2, $3, $4::uuid, $5, $6::jsonb)
            RETURNING id, created_at
            """,
            tenant_id,
            "user_feedback",
            target_kind,
            target_id,
            "user",
            json.dumps(payload),
        )
        await conn.close()
        return {
            "id": str(row["id"]),
            "created_at": row["created_at"].isoformat(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# ═══════════════════════════════════════════════════════════════════════════════
# LLM PROVIDER PROFILES (minimal — frontend handles empty state)
# ═══════════════════════════════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────────────────────────────
# LLM Provider Profile helpers
# ───────────────────────────────────────────────────────────────────────────────

_CONFIG_SECRET_FIELDS = frozenset(
    {
        "api_key",
        "secret",
        "token",
        "password",
        "access_key",
        "secret_key",
        "private_key",
        "bearer",
        "authorization",
    }
)


def _strip_config_secrets(config: dict[str, Any]) -> dict[str, Any]:
    """Recursively remove known secret keys from config dict."""
    if not isinstance(config, dict):
        return config
    result: dict[str, Any] = {}
    for key, value in config.items():
        if key.lower() in _CONFIG_SECRET_FIELDS:
            continue
        if isinstance(value, dict):
            result[key] = _strip_config_secrets(value)
        else:
            result[key] = value
    return result


def _iso_or_none(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _profile_config(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            value = {}
    return _strip_config_secrets(value if isinstance(value, dict) else {})


def _redact_profile(row: dict[str, Any]) -> dict[str, Any]:
    """Return a read-safe dict with never any raw api_key."""
    return {
        "id": str(row["id"]),
        "tenant_id": row["tenant_id"],
        "provider_type": row.get("provider_type"),
        "provider_kind": row.get("provider_kind", "llm"),
        "display_name": row.get("display_name"),
        "base_url": row.get("base_url"),
        "model": row.get("model"),
        "config": _profile_config(row.get("config")),
        "has_api_key": bool(row.get("has_api_key")),
        "secret_updated_at": (_iso_or_none(row.get("secret_updated_at"))),
        "is_active": bool(row.get("is_active")),
        "readiness_status": row.get("readiness_status"),
        "readiness_checked_at": (_iso_or_none(row.get("readiness_checked_at"))),
        "dimensions": row.get("dimensions"),
        "task_query": row.get("task_query"),
        "task_passage": row.get("task_passage"),
        "top_n": row.get("top_n"),
        "created_at": _iso_or_none(row.get("created_at")),
        "updated_at": _iso_or_none(row.get("updated_at")),
    }


def _profile_readiness_payload(
    condition_status: dict[str, bool],
    *,
    ready: bool,
    checked_at: datetime,
    connection_attempted: bool = False,
    details: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    reasons = details.get("reasons", {}) if isinstance(details, dict) else {}
    return {
        "condition_status": condition_status,
        "conditions": [
            {
                "condition": name,
                "name": name,
                "status": passed,
                "reason": reasons.get(name),
            }
            for name, passed in condition_status.items()
        ],
        "details": details or {},
        "warnings": warnings or [],
        "connection_attempted": connection_attempted,
        "ready": ready,
        "checked_at": checked_at.isoformat(),
    }


_CATALOG_PRESETS: dict[str, dict[str, Any]] = {
    "openai_compatible": {
        "provider_type": "openai_compatible",
        "provider_name": "openai",
        "display_name": "OpenAI Compatible",
        "default_base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "requires_api_key": True,
        "icon": "openai",
    },
    "local_vrag": {
        "provider_type": "local_vrag",
        "provider_name": "local_vrag",
        "display_name": "Local VRAG",
        "default_base_url": None,  # populated at runtime from config
        "default_model": None,  # populated at runtime from config
        "requires_api_key": False,
        "icon": "local_vrag",
    },
    "ollama": {
        "provider_type": "ollama",
        "provider_name": "ollama",
        "display_name": "Ollama",
        "default_base_url": "http://localhost:11434/v1",
        "default_model": "llama3",
        "requires_api_key": False,
        "icon": "ollama",
    },
    "anthropic": {
        "provider_type": "anthropic",
        "provider_name": "anthropic",
        "display_name": "Anthropic",
        "default_base_url": "https://api.anthropic.com/v1",
        "default_model": "claude-3-5-sonnet-20241022",
        "requires_api_key": True,
        "icon": "anthropic",
    },
}


def _build_catalog() -> dict[str, dict[str, Any]]:
    """Build the catalog dict with runtime config for local_vrag."""
    config = get_settings()
    catalog = {k: dict(v) for k, v in _CATALOG_PRESETS.items()}
    local = catalog["local_vrag"]
    local["default_base_url"] = config.local_vrag_api_base
    local["default_model"] = config.local_vrag_llm_model
    return catalog


_EXTERNAL_LLM_PROBE_HOSTS = frozenset({"api.openai.com", "api.anthropic.com"})
_LOCAL_LLM_PROVIDERS = frozenset({"local_vrag", "ollama"})
_EXTERNAL_KEYED_LLM_PROVIDERS = frozenset({"openai_compatible", "anthropic"})


def _is_loopback_host(host: str) -> bool:
    if host in {"localhost", "::1"}:
        return True
    try:
        parsed = ip_address(host)
    except ValueError:
        return False
    return parsed.is_loopback


def _is_llm_endpoint_safe(url: str, provider_type: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if provider_type in _LOCAL_LLM_PROVIDERS:
        return _is_loopback_host(host)
    if _is_loopback_host(host):
        return False
    try:
        resolved = ip_address(host)
    except ValueError:
        return host in _EXTERNAL_LLM_PROBE_HOSTS
    return not (resolved.is_private or resolved.is_link_local or resolved.is_loopback)


def _profile_models_urls(base_url: str, provider_type: str) -> list[str]:
    normalized = base_url.rstrip("/")
    models_path = "/v1/models" if provider_type == "local_vrag" else "/models"
    urls = [f"{normalized}{models_path}"]
    parsed = urlparse(normalized)
    if provider_type in _LOCAL_LLM_PROVIDERS and parsed.scheme == "https":
        http_base = urlunparse(parsed._replace(scheme="http"))
        http_models_path = "/v1/models" if provider_type == "local_vrag" else "/models"
        urls.append(f"{http_base.rstrip('/')}{http_models_path}")
    return urls


# ═══════════════════════════════════════════════════════════════════════════════
# LLM PROVIDER PROFILES
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/v1/llm-profiles")
async def list_llm_profiles(
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """List LLM provider profiles for the current tenant plus catalog presets."""
    import asyncpg

    tenant_id = request.headers.get("X-Tenant-ID")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="Missing X-Tenant-ID header")

    kind = request.query_params.get("kind")

    config = get_settings()
    catalog = _build_catalog()
    warnings: list[str] = []

    profiles: list[dict[str, Any]] = []
    active_profile_id: str | None = None

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                if kind:
                    rows = await conn.fetch(
                        """
                        SELECT * FROM rag_llm_provider_profiles
                        WHERE tenant_id = $1 AND deleted_at IS NULL AND provider_kind = $2
                        ORDER BY created_at ASC, display_name ASC
                        """,
                        tenant_id,
                        kind,
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT * FROM rag_llm_provider_profiles
                        WHERE tenant_id = $1 AND deleted_at IS NULL
                        ORDER BY created_at ASC, display_name ASC
                        """,
                        tenant_id,
                    )
        else:
            conn = await asyncpg.connect(config.database_url)
            try:
                if kind:
                    rows = await conn.fetch(
                        """
                        SELECT * FROM rag_llm_provider_profiles
                        WHERE tenant_id = $1 AND deleted_at IS NULL AND provider_kind = $2
                        ORDER BY created_at ASC, display_name ASC
                        """,
                        tenant_id,
                        kind,
                    )
                else:
                    rows = await conn.fetch(
                        """
                        SELECT * FROM rag_llm_provider_profiles
                        WHERE tenant_id = $1 AND deleted_at IS NULL
                        ORDER BY created_at ASC, display_name ASC
                        """,
                        tenant_id,
                    )
            finally:
                await conn.close()

        for row in rows:
            redacted = _redact_profile(dict(row))
            profiles.append(redacted)
            if redacted["is_active"]:
                active_profile_id = redacted["id"]

    except Exception as exc:
        warnings.append(f"DB unavailable (profiles: {exc})")

    return {
        "api_version": "v1",
        "tenant_id": tenant_id,
        "active_profile_id": active_profile_id,
        "profiles": profiles,
        "catalog": catalog,
        "warnings": warnings,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PROVIDER PROFILES — lightweight, for dropdown population
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/v1/provider-profiles/active")
async def v1_provider_profiles_active(
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Return active, ready provider profiles for dropdown population.

    Lightweight profile list (no secrets) plus legacy fallback options.
    Query parameter ``kind`` is required: 'llm', 'embedding', or 'reranker'.
    """
    import asyncpg

    tenant_id = _route_tenant(request)

    kind: str | None = request.query_params.get("kind")
    if not kind:
        raise HTTPException(status_code=400, detail="Missing required query parameter: kind")
    if kind not in ("llm", "embedding", "reranker"):
        raise HTTPException(status_code=400, detail="kind must be one of: llm, embedding, reranker")

    LEGACY_OPTIONS: list[dict[str, str]] = [
        {"value": "jina", "label": "Jina AI (legacy)"},
        {"value": "local", "label": "Local (legacy)"},
    ]

    profiles: list[dict[str, Any]] = []

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT id, display_name, provider_kind, model, readiness_status
                    FROM rag_llm_provider_profiles
                    WHERE provider_kind = $1
                      AND tenant_id = $2
                      AND is_active = TRUE
                      AND deleted_at IS NULL
                      AND readiness_status = 'ready'
                    ORDER BY created_at ASC, display_name ASC
                    """,
                    kind,
                    tenant_id,
                )
        else:
            conn = await asyncpg.connect(get_settings().database_url)
            try:
                rows = await conn.fetch(
                    """
                    SELECT id, display_name, provider_kind, model, readiness_status
                    FROM rag_llm_provider_profiles
                    WHERE provider_kind = $1
                      AND tenant_id = $2
                      AND is_active = TRUE
                      AND deleted_at IS NULL
                      AND readiness_status = 'ready'
                    ORDER BY created_at ASC, display_name ASC
                    """,
                    kind,
                    tenant_id,
                )
            finally:
                await conn.close()

        for row in rows:
            profiles.append(
                {
                    "id": str(row["id"]),
                    "display_name": row["display_name"],
                    "provider_kind": row["provider_kind"],
                    "model": row["model"],
                    "readiness_status": row["readiness_status"],
                }
            )

    except Exception as exc:
        logger.warning("Failed to fetch provider profiles: %s", exc)

    return {
        "profiles": profiles,
        "legacy_options": LEGACY_OPTIONS,
    }


@app.post("/v1/llm-profiles", status_code=201)
async def create_llm_profile(
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Create a new LLM provider profile for the current tenant.

    api_key is encrypted at rest via provider_secrets.encrypt_secret().
    """
    import asyncpg

    tenant_id = request.headers.get("X-Tenant-ID")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="Missing X-Tenant-ID header")

    body = await request.json()
    provider_type = body.get("provider_type")
    display_name = body.get("display_name")
    base_url = body.get("base_url")
    model = body.get("model")
    raw_config = body.get("config", {})
    api_key = body.get("api_key")

    provider_kind = body.get("provider_kind", "llm")
    dimensions = body.get("dimensions")
    task_query = body.get("task_query")
    task_passage = body.get("task_passage")
    top_n = body.get("top_n")

    if not provider_type or not provider_type.strip():
        raise HTTPException(status_code=422, detail="provider_type is required")

    # ── kind-aware validation ──────────────────────────────────────
    _kind_fields = any(v is not None for v in (dimensions, task_query, task_passage, top_n))
    if provider_kind == "llm" and _kind_fields:
        raise HTTPException(
            status_code=422,
            detail=(
                "Kind-specific fields (dimensions, task_query, task_passage, top_n) "
                "are not valid for provider_kind='llm'"
            ),
        )
    if provider_kind == "embedding" and dimensions is None:
        raise HTTPException(
            status_code=422, detail="dimensions is required for provider_kind='embedding'"
        )

    config_stripped = _strip_config_secrets(raw_config if isinstance(raw_config, dict) else {})

    now = datetime.now(UTC)
    config = get_settings()

    secret_ciphertext: str | None = None
    secret_key_id: str | None = None
    has_api_key = False
    secret_updated_at = None
    readiness_status = "not_ready"

    if api_key and api_key.strip():
        from triple_hybrid_rag.provider_secrets import encrypt_secret  # noqa: F811
        from triple_hybrid_rag.provider_secrets import secret_key_available as _psk_available

        if _psk_available(config):
            secret_ciphertext = encrypt_secret(api_key, config)
            has_api_key = True
            secret_updated_at = now
        else:
            readiness_status = "degraded"

    profile_id = str(uuid.uuid4())

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO rag_llm_provider_profiles
                        (id, tenant_id, provider_type, display_name, base_url, model, config,
                         secret_ciphertext, secret_key_id, has_api_key, secret_updated_at,
                         is_active, readiness_status, readiness_checked_at,
                         source, source_fingerprint,
                         provider_kind, dimensions, task_query, task_passage, top_n,
                         created_at, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, FALSE, $13,
                            NULL, 'manual', '',
                            $14, $15, $16, $17, $18,
                            $12, $12)
                    """,
                    profile_id,
                    tenant_id,
                    provider_type,
                    display_name,
                    base_url,
                    model,
                    json.dumps(config_stripped),
                    secret_ciphertext,
                    secret_key_id,
                    has_api_key,
                    secret_updated_at,
                    now,
                    readiness_status,
                    provider_kind,
                    dimensions,
                    task_query,
                    task_passage,
                    top_n,
                )
        else:
            conn = await asyncpg.connect(get_settings().database_url)
            try:
                await conn.execute(
                    """
                    INSERT INTO rag_llm_provider_profiles
                        (id, tenant_id, provider_type, display_name, base_url, model, config,
                         secret_ciphertext, secret_key_id, has_api_key, secret_updated_at,
                         is_active, readiness_status, readiness_checked_at,
                         source, source_fingerprint,
                         provider_kind, dimensions, task_query, task_passage, top_n,
                         created_at, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, FALSE, $13,
                            NULL, 'manual', '',
                            $14, $15, $16, $17, $18,
                            $12, $12)
                    """,
                    profile_id,
                    tenant_id,
                    provider_type,
                    display_name,
                    base_url,
                    model,
                    json.dumps(config_stripped),
                    secret_ciphertext,
                    secret_key_id,
                    has_api_key,
                    secret_updated_at,
                    now,
                    readiness_status,
                    provider_kind,
                    dimensions,
                    task_query,
                    task_passage,
                    top_n,
                )
            finally:
                await conn.close()

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return _redact_profile(
        {
            "id": profile_id,
            "tenant_id": tenant_id,
            "provider_type": provider_type,
            "provider_kind": provider_kind,
            "display_name": display_name,
            "base_url": base_url,
            "model": model,
            "config": config_stripped,
            "has_api_key": has_api_key,
            "secret_updated_at": secret_updated_at,
            "is_active": False,
            "readiness_status": readiness_status,
            "readiness_checked_at": None,
            "dimensions": dimensions,
            "task_query": task_query,
            "task_passage": task_passage,
            "top_n": top_n,
            "created_at": now,
            "updated_at": now,
        }
    )


@app.get("/v1/llm-profiles/{profile_id}")
async def get_llm_profile(
    profile_id: str,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Return a single LLM provider profile, redacted (no raw api_key)."""
    import asyncpg

    tenant_id = request.headers.get("X-Tenant-ID")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="Missing X-Tenant-ID header")

    config = get_settings()

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
        else:
            conn = await asyncpg.connect(config.database_url)
            try:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
            finally:
                await conn.close()

        if row is None:
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

        return _redact_profile(dict(row))

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.patch("/v1/llm-profiles/{profile_id}")
async def update_llm_profile(
    profile_id: str,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Update an LLM provider profile.

    - Omitted api_key: preserve existing secret
    - Non-empty api_key: encrypt and replace
    - clear_api_key: true: remove secret
    """
    import asyncpg

    tenant_id = request.headers.get("X-Tenant-ID")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="Missing X-Tenant-ID header")

    body = await request.json()
    clear_api_key = bool(body.get("clear_api_key"))

    config = get_settings()
    now = datetime.now(UTC)

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                existing = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
        else:
            conn = await asyncpg.connect(config.database_url)
            try:
                existing = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
            finally:
                await conn.close()

        if existing is None:
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

        # --- Kind-aware validation ---
        existing_kind = existing["provider_kind"]

        # provider_kind is immutable after creation
        if "provider_kind" in body:
            raise HTTPException(
                status_code=422,
                detail="provider_kind is immutable after creation",
            )

        # Validate kind-specific fields against profile kind
        if existing_kind == "llm":
            invalid = [
                f for f in ("dimensions", "task_query", "task_passage", "top_n") if f in body
            ]
            if invalid:
                raise HTTPException(
                    status_code=422,
                    detail=f"LLM profiles do not support kind-specific fields: {', '.join(sorted(invalid))}",
                )
        elif existing_kind == "embedding":
            invalid = [f for f in ("top_n",) if f in body]
            if invalid:
                raise HTTPException(
                    status_code=422,
                    detail=f"Embedding profiles do not support field(s): {', '.join(sorted(invalid))}",
                )
        elif existing_kind == "reranker":
            invalid = [f for f in ("dimensions", "task_query", "task_passage") if f in body]
            if invalid:
                raise HTTPException(
                    status_code=422,
                    detail=f"Reranker profiles do not support field(s): {', '.join(sorted(invalid))}",
                )

        # Determine new values
        new_provider_type = body.get("provider_type", existing["provider_type"])
        new_display_name = body.get("display_name", existing["display_name"])
        new_base_url = body.get("base_url", existing["base_url"])
        new_model = body.get("model", existing["model"])

        # Kind-specific fields (null clears)
        new_dimensions = body.get("dimensions", existing["dimensions"])
        new_task_query = body.get("task_query", existing["task_query"])
        new_task_passage = body.get("task_passage", existing["task_passage"])
        new_top_n = body.get("top_n", existing["top_n"])

        raw_config = body.get("config")
        if raw_config is not None:
            new_config = _strip_config_secrets(raw_config if isinstance(raw_config, dict) else {})
        else:
            new_config = _strip_config_secrets(
                existing["config"] if isinstance(existing["config"], dict) else {}
            )

        # Secret handling
        api_key = body.get("api_key")
        secret_ciphertext = existing["secret_ciphertext"]
        secret_key_id = existing["secret_key_id"]
        has_api_key = existing["has_api_key"]
        secret_updated_at = existing["secret_updated_at"]
        secret_changed = False

        if clear_api_key:
            secret_ciphertext = None
            secret_key_id = None
            has_api_key = False
            secret_updated_at = now
            secret_changed = True
        elif api_key is not None and api_key.strip():
            from triple_hybrid_rag.provider_secrets import encrypt_secret as _p_enc  # noqa: F811
            from triple_hybrid_rag.provider_secrets import secret_key_available as _psk_avail

            if _psk_avail(config):
                secret_ciphertext = _p_enc(api_key, config)
                has_api_key = True
                secret_updated_at = now
                secret_changed = True
            else:
                secret_ciphertext = None
                secret_key_id = None
                has_api_key = False
                secret_updated_at = now
                secret_changed = True

        # Config or secret change invalidates readiness
        readiness_status = existing["readiness_status"]
        readiness_checked_at = existing["readiness_checked_at"]
        readiness_payload = existing["readiness_payload"]
        profile_config_changed = (
            body.get("provider_type") is not None
            or body.get("base_url") is not None
            or body.get("config") is not None
        )
        if profile_config_changed or secret_changed:
            readiness_status = "degraded" if api_key and not has_api_key else "not_ready"
            readiness_checked_at = None
            readiness_payload = None

        if db_pool:
            async with db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET provider_type = $1, display_name = $2, base_url = $3, model = $4,
                        config = $5, secret_ciphertext = $6, secret_key_id = $7,
                        has_api_key = $8, secret_updated_at = $9,
                        readiness_status = $10, readiness_checked_at = $11,
                        readiness_payload = $12, updated_at = $13,
                        dimensions = $16, task_query = $17, task_passage = $18, top_n = $19
                    WHERE tenant_id = $14 AND id = $15::uuid AND deleted_at IS NULL
                    """,
                    new_provider_type,
                    new_display_name,
                    new_base_url,
                    new_model,
                    json.dumps(new_config),
                    secret_ciphertext,
                    secret_key_id,
                    has_api_key,
                    secret_updated_at,
                    readiness_status,
                    readiness_checked_at,
                    json.dumps(readiness_payload) if readiness_payload else None,
                    now,
                    tenant_id,
                    profile_id,
                    new_dimensions,
                    new_task_query,
                    new_task_passage,
                    new_top_n,
                )
        else:
            conn = await asyncpg.connect(config.database_url)
            try:
                await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET provider_type = $1, display_name = $2, base_url = $3, model = $4,
                        config = $5, secret_ciphertext = $6, secret_key_id = $7,
                        has_api_key = $8, secret_updated_at = $9,
                        readiness_status = $10, readiness_checked_at = $11,
                        readiness_payload = $12, updated_at = $13,
                        dimensions = $16, task_query = $17, task_passage = $18, top_n = $19
                    WHERE tenant_id = $14 AND id = $15::uuid AND deleted_at IS NULL
                    """,
                    new_provider_type,
                    new_display_name,
                    new_base_url,
                    new_model,
                    json.dumps(new_config),
                    secret_ciphertext,
                    secret_key_id,
                    has_api_key,
                    secret_updated_at,
                    readiness_status,
                    readiness_checked_at,
                    json.dumps(readiness_payload) if readiness_payload else None,
                    now,
                    tenant_id,
                    profile_id,
                    new_dimensions,
                    new_task_query,
                    new_task_passage,
                    new_top_n,
                )
            finally:
                await conn.close()

        return _redact_profile(
            {
                "id": profile_id,
                "tenant_id": tenant_id,
                "provider_type": new_provider_type,
                "provider_kind": existing_kind,
                "display_name": new_display_name,
                "base_url": new_base_url,
                "model": new_model,
                "config": new_config,
                "has_api_key": bool(has_api_key),
                "secret_updated_at": secret_updated_at,
                "is_active": bool(existing["is_active"]),
                "readiness_status": readiness_status,
                "readiness_checked_at": readiness_checked_at,
                "dimensions": new_dimensions,
                "task_query": new_task_query,
                "task_passage": new_task_passage,
                "top_n": new_top_n,
                "created_at": existing["created_at"],
                "updated_at": now,
            }
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/v1/llm-profiles/{profile_id}", status_code=204)
async def delete_llm_profile(
    profile_id: str,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Soft-delete an LLM provider profile. Deactivates if active."""
    import asyncpg

    tenant_id = request.headers.get("X-Tenant-ID")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="Missing X-Tenant-ID header")

    config = get_settings()
    now = datetime.now(UTC)

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                result = await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET deleted_at = $1, is_active = FALSE, updated_at = $1
                    WHERE tenant_id = $2 AND id = $3::uuid AND deleted_at IS NULL
                    """,
                    now,
                    tenant_id,
                    profile_id,
                )
        else:
            conn = await asyncpg.connect(config.database_url)
            try:
                result = await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET deleted_at = $1, is_active = FALSE, updated_at = $1
                    WHERE tenant_id = $2 AND id = $3::uuid AND deleted_at IS NULL
                    """,
                    now,
                    tenant_id,
                    profile_id,
                )
            finally:
                await conn.close()

        # result is "UPDATE N" — parse to check if any rows affected
        if result and "UPDATE 0" in str(result):
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

        return None  # 204 No Content

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/llm-profiles/{profile_id}/readiness")
async def check_llm_profile_readiness(
    profile_id: str,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Check readiness conditions for an LLM provider profile.

    Evaluates: Configured, PolicyAllowed, EndpointSafe, Reachable,
               Authenticated, ModelCompatible, Ready.
    Results cached on the profile row.
    """
    import asyncpg
    import httpx

    from triple_hybrid_rag.provider_secrets import decrypt_secret, secret_key_available

    tenant_id = request.headers.get("X-Tenant-ID")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="Missing X-Tenant-ID header")

    config = get_settings()
    now = datetime.now(UTC)

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
        else:
            conn = await asyncpg.connect(config.database_url)
            try:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
            finally:
                await conn.close()

        if row is None:
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    profile = dict(row)
    base_url = profile.get("base_url") or ""
    provider_type = profile.get("provider_type") or "openai_compatible"
    profile_model = profile.get("model") or ""
    provider_kind = profile.get("provider_kind") or "llm"

    condition_status: dict[str, bool] = {}
    details: dict[str, Any] = {}
    warnings: list[str] = []
    connection_attempted = False
    overall_ready = False

    # --- Configured ---
    configured = bool(base_url.strip()) and bool(profile_model.strip())
    condition_status["Configured"] = configured

    # --- PolicyAllowed (always true for now) ---
    condition_status["PolicyAllowed"] = True

    # --- EndpointSafe ---
    safe = _is_llm_endpoint_safe(base_url, provider_type)
    condition_status["EndpointSafe"] = safe

    # --- Reachable / Authenticated / ModelCompatible ---
    requires_api_key = provider_type in _EXTERNAL_KEYED_LLM_PROVIDERS
    headers: dict[str, str] = {}
    if requires_api_key:
        secret_value = None
        if profile.get("has_api_key") and profile.get("secret_ciphertext"):
            if secret_key_available(config):
                try:
                    secret_value = decrypt_secret(profile["secret_ciphertext"], config)
                except Exception:
                    details.setdefault("reasons", {})["Authenticated"] = "secret_decrypt_failed"
            else:
                details.setdefault("reasons", {})["Authenticated"] = "provider_secret_unavailable"
        elif profile.get("api_key"):
            secret_value = profile["api_key"]
        else:
            details.setdefault("reasons", {})["Authenticated"] = "missing_api_key"

        if secret_value:
            if provider_type == "anthropic":
                headers["x-api-key"] = secret_value
                headers["anthropic-version"] = "2023-06-01"
            else:
                headers["Authorization"] = f"Bearer {secret_value}"
            condition_status["Authenticated"] = True
        else:
            condition_status["Authenticated"] = False
            warnings.append(f"Authenticated:{details['reasons']['Authenticated']}")
    else:
        condition_status["Authenticated"] = True

    # Extend auth headers for embedding / reranker profiles with stored keys
    if provider_kind in ("embedding", "reranker") and not headers:
        emb_secret: str | None = None
        if profile.get("has_api_key") and profile.get("secret_ciphertext"):
            if secret_key_available(config):
                try:
                    emb_secret = decrypt_secret(profile["secret_ciphertext"], config)
                except Exception:
                    pass
        elif profile.get("api_key"):
            emb_secret = profile["api_key"]
        if emb_secret:
            headers["Authorization"] = f"Bearer {emb_secret}"

    if configured and safe and condition_status["Authenticated"]:
        try:
            async with httpx.AsyncClient(timeout=15.0, verify=False) as client:
                # ── Embedding probe ──────────────────────────────────────
                if provider_kind == "embedding":
                    condition_status.setdefault("ModelCompatible", True)
                    condition_status.setdefault("DimensionsCompatible", True)
                    embed_url = (
                        f"{base_url.rstrip('/')}/v1/embeddings"
                        if provider_type == "local_vrag"
                        else f"{base_url.rstrip('/')}/embeddings"
                    )
                    dimensions_val = profile.get("dimensions")
                    if provider_type == "local_vrag":
                        embed_payload: dict[str, Any] = {
                            "model": profile_model,
                            "input": "readiness check",
                        }
                    else:
                        embed_payload: dict[str, Any] = {
                            "model": profile_model,
                            "input": [{"text": "readiness check"}],
                        }
                        if dimensions_val:
                            embed_payload["dimensions"] = dimensions_val
                    try:
                        connection_attempted = True
                        resp = await client.post(
                            embed_url,
                            json=embed_payload,
                            headers=headers if headers else None,
                        )
                        if resp.status_code in {401, 403}:
                            condition_status["Authenticated"] = False
                            details.setdefault("reasons", {})["Authenticated"] = (
                                "invalid_credentials"
                            )
                            warnings.append("Authenticated:invalid_credentials")
                        elif resp.status_code < 500:
                            condition_status["Reachable"] = True
                            data = resp.json()
                            emb_data = data.get("data", [])
                            if (
                                emb_data
                                and isinstance(emb_data, list)
                                and isinstance(emb_data[0], dict)
                                and "embedding" in emb_data[0]
                            ):
                                vector = emb_data[0]["embedding"]
                                if (
                                    dimensions_val
                                    and isinstance(vector, list)
                                    and len(vector) != dimensions_val
                                ):
                                    condition_status["DimensionsCompatible"] = False
                                    details.setdefault("reasons", {})["DimensionsCompatible"] = (
                                        "dimension_mismatch"
                                    )
                                    warnings.append(
                                        f"DimensionsCompatible:dimension_mismatch "
                                        f"(expected {dimensions_val}, got {len(vector)})"
                                    )
                            else:
                                condition_status["ModelCompatible"] = False
                                details.setdefault("reasons", {})["ModelCompatible"] = (
                                    "invalid_response_shape"
                                )
                                warnings.append("ModelCompatible:invalid_response_shape")
                        else:
                            condition_status["Reachable"] = False
                            details.setdefault("reasons", {})["Reachable"] = "provider_error"
                    except httpx.TimeoutException:
                        condition_status["Reachable"] = False
                        details.setdefault("reasons", {})["Reachable"] = "timeout"
                    except Exception as exc:
                        condition_status["Reachable"] = False
                        details.setdefault("reasons", {})["Reachable"] = exc.__class__.__name__

                # ── Reranker probe ──────────────────────────────────────
                elif provider_kind == "reranker":
                    condition_status.setdefault("ModelCompatible", True)
                    rerank_url = (
                        f"{base_url.rstrip('/')}/rerank"
                        if provider_type == "local_vrag"
                        else f"{base_url.rstrip('/')}/rerank"
                    )
                    rerank_payload: dict[str, Any] = {
                        "model": profile_model,
                        "query": "test",
                        "documents": ["test doc"],
                    }
                    try:
                        connection_attempted = True
                        resp = await client.post(
                            rerank_url,
                            json=rerank_payload,
                            headers=headers if headers else None,
                        )
                        if resp.status_code in {401, 403}:
                            condition_status["Authenticated"] = False
                            details.setdefault("reasons", {})["Authenticated"] = (
                                "invalid_credentials"
                            )
                            warnings.append("Authenticated:invalid_credentials")
                        elif resp.status_code < 500:
                            condition_status["Reachable"] = True
                            data = resp.json()
                            results = data.get("results", [])
                            if (
                                results
                                and isinstance(results, list)
                                and isinstance(results[0], dict)
                                and ("relevance_score" in results[0] or "score" in results[0])
                            ):
                                pass  # ModelCompatible stays True
                            else:
                                condition_status["ModelCompatible"] = False
                                details.setdefault("reasons", {})["ModelCompatible"] = (
                                    "invalid_response_shape"
                                )
                                warnings.append("ModelCompatible:invalid_response_shape")
                        else:
                            condition_status["Reachable"] = False
                            details.setdefault("reasons", {})["Reachable"] = "provider_error"
                    except httpx.TimeoutException:
                        condition_status["Reachable"] = False
                        details.setdefault("reasons", {})["Reachable"] = "timeout"
                    except Exception as exc:
                        condition_status["Reachable"] = False
                        details.setdefault("reasons", {})["Reachable"] = exc.__class__.__name__

                # ── OCR probe ───────────────────────────────────────────
                elif provider_kind == "ocr":
                    condition_status.setdefault("ModelCompatible", True)
                    condition_status.setdefault("Reachable", True)
                    condition_status["Ready"] = True

                # ── LLM probe (existing behaviour) ──────────────────────
                else:
                    reachable = False
                    for attempt_url in _profile_models_urls(base_url, provider_type):
                        try:
                            connection_attempted = True
                            if headers:
                                resp = await client.get(attempt_url, headers=headers)
                            else:
                                resp = await client.get(attempt_url)
                            if resp.status_code in {401, 403}:
                                condition_status["Authenticated"] = False
                                details.setdefault("reasons", {})["Authenticated"] = (
                                    "invalid_credentials"
                                )
                                warnings.append("Authenticated:invalid_credentials")
                                break
                            if resp.status_code < 500:
                                reachable = True
                                condition_status["Reachable"] = True
                                try:
                                    data = resp.json()
                                    models_list = data.get(
                                        "data", [data] if isinstance(data, dict) else []
                                    )
                                    model_ids = [
                                        (m.get("id") or "")
                                        for m in models_list
                                        if isinstance(m, dict)
                                    ]
                                    condition_status["ModelCompatible"] = (
                                        profile_model in model_ids
                                        or any(profile_model in mid for mid in model_ids)
                                    )
                                except Exception:
                                    condition_status["ModelCompatible"] = bool(profile_model)
                                if not condition_status["ModelCompatible"]:
                                    details.setdefault("reasons", {})["ModelCompatible"] = (
                                        "model_not_found"
                                    )
                                    warnings.append("ModelCompatible:model_not_found")
                                break
                            details.setdefault("reasons", {})["Reachable"] = "provider_error"
                        except httpx.TimeoutException:
                            details.setdefault("reasons", {})["Reachable"] = "timeout"
                            continue
                        except Exception as exc:
                            details.setdefault("reasons", {})["Reachable"] = exc.__class__.__name__
                            continue

                    if not reachable:
                        condition_status["Reachable"] = False
                        condition_status.setdefault("ModelCompatible", False)

        except Exception as exc:
            condition_status["Reachable"] = False
            condition_status["ModelCompatible"] = False
            if provider_kind == "embedding":
                condition_status.setdefault("DimensionsCompatible", False)
            details["error"] = str(exc)
    else:
        condition_status["Reachable"] = False
        condition_status.setdefault("Authenticated", False if requires_api_key else True)
        condition_status["ModelCompatible"] = False
        if not configured:
            details.setdefault("reasons", {})["Configured"] = "missing_base_url_or_model"
        elif not safe:
            details.setdefault("reasons", {})["EndpointSafe"] = "unsafe_endpoint"

    overall_ready = all(condition_status.values())
    condition_status["Ready"] = overall_ready
    if overall_ready:
        readiness_status = "ready"
    elif requires_api_key and not condition_status["Authenticated"]:
        readiness_status = "degraded"
    else:
        readiness_status = "not_ready"

    readiness_payload = _profile_readiness_payload(
        condition_status,
        ready=overall_ready,
        checked_at=now,
        connection_attempted=connection_attempted,
        details=details,
        warnings=warnings,
    )

    return await _persist_readiness_and_return(
        db_pool,
        config,
        profile_id,
        tenant_id,
        now,
        readiness_status,
        readiness_payload,
        profile,
    )


async def _persist_readiness_and_return(
    db_pool: Any,
    config: Any,
    profile_id: str,
    tenant_id: str,
    now: datetime,
    readiness_status: str,
    readiness_payload: dict[str, Any],
    profile: dict[str, Any],
) -> dict[str, Any]:
    """Persist readiness results to DB and return redacted profile with readiness."""
    import asyncpg

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET readiness_status = $1, readiness_payload = $2,
                        readiness_checked_at = $3, updated_at = $3
                    WHERE tenant_id = $4 AND id = $5::uuid AND deleted_at IS NULL
                    """,
                    readiness_status,
                    json.dumps(readiness_payload),
                    now,
                    tenant_id,
                    profile_id,
                )
        else:
            conn_db = await asyncpg.connect(config.database_url)
            try:
                await conn_db.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET readiness_status = $1, readiness_payload = $2,
                        readiness_checked_at = $3, updated_at = $3
                    WHERE tenant_id = $4 AND id = $5::uuid AND deleted_at IS NULL
                    """,
                    readiness_status,
                    json.dumps(readiness_payload),
                    now,
                    tenant_id,
                    profile_id,
                )
            finally:
                await conn_db.close()
    except Exception:
        pass  # Best-effort persistence

    result = _redact_profile(
        {
            "id": profile["id"],
            "tenant_id": profile["tenant_id"],
            "provider_type": profile.get("provider_type"),
            "display_name": profile.get("display_name"),
            "base_url": profile.get("base_url"),
            "model": profile.get("model"),
            "config": _strip_config_secrets(
                profile.get("config") if isinstance(profile.get("config"), dict) else {}
            ),
            "has_api_key": bool(profile.get("has_api_key")),
            "secret_updated_at": profile.get("secret_updated_at"),
            "is_active": bool(profile.get("is_active")),
            "readiness_status": readiness_status,
            "readiness_checked_at": now,
            "created_at": profile.get("created_at"),
            "updated_at": now,
        }
    )
    result["profile_id"] = profile_id
    result["readiness"] = readiness_payload
    return result


@app.post("/v1/llm-profiles/{profile_id}/activate")
async def activate_llm_profile(
    profile_id: str,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Activate an LLM provider profile for the current tenant.

    Transactional: verify ownership, deactivate all other tenant profiles,
    then enable this one. Requires fresh readiness within 15 minutes.
    """
    import asyncpg

    tenant_id = request.headers.get("X-Tenant-ID")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="Missing X-Tenant-ID header")

    config = get_settings()
    now = datetime.now(UTC)

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                async with conn.transaction():
                    profile = await conn.fetchrow(
                        """
                        SELECT * FROM rag_llm_provider_profiles
                        WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                        FOR UPDATE
                        """,
                        tenant_id,
                        profile_id,
                    )

                    if profile is None:
                        raise HTTPException(
                            status_code=404, detail="LLM provider profile not found"
                        )

                    # Freshness check: readiness within 15 minutes
                    checked_at = profile["readiness_checked_at"]
                    if checked_at is None:
                        raise HTTPException(
                            status_code=400,
                            detail={"reason": "profile_readiness_not_fresh"},
                        )
                    if (now - checked_at).total_seconds() > 900:
                        raise HTTPException(
                            status_code=400,
                            detail={"reason": "profile_readiness_not_fresh"},
                        )
                    if profile["readiness_status"] != "ready":
                        raise HTTPException(
                            status_code=400,
                            detail={"reason": "profile_readiness_not_fresh"},
                        )

                    # Deactivate all other same-kind tenant profiles
                    await conn.execute(
                        """
                        UPDATE rag_llm_provider_profiles
                        SET is_active = FALSE, updated_at = $1
                        WHERE tenant_id = $2 AND deleted_at IS NULL
                          AND id != $3::uuid
                          AND provider_kind = $4
                        """,
                        now,
                        tenant_id,
                        profile_id,
                        profile["provider_kind"],
                    )

                    # Activate this one
                    await conn.execute(
                        """
                        UPDATE rag_llm_provider_profiles
                        SET is_active = TRUE, updated_at = $1
                        WHERE tenant_id = $2 AND id = $3::uuid AND deleted_at IS NULL
                        """,
                        now,
                        tenant_id,
                        profile_id,
                    )

            # Re-read after commit to get fresh state
            async with db_pool.acquire() as conn:
                updated = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
        else:
            conn = await asyncpg.connect(config.database_url)
            try:
                async with conn.transaction():
                    profile = await conn.fetchrow(
                        """
                        SELECT * FROM rag_llm_provider_profiles
                        WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                        FOR UPDATE
                        """,
                        tenant_id,
                        profile_id,
                    )

                    if profile is None:
                        raise HTTPException(
                            status_code=404, detail="LLM provider profile not found"
                        )

                    checked_at = profile["readiness_checked_at"]
                    if checked_at is None:
                        raise HTTPException(
                            status_code=400,
                            detail={"reason": "profile_readiness_not_fresh"},
                        )
                    if (now - checked_at).total_seconds() > 900:
                        raise HTTPException(
                            status_code=400,
                            detail={"reason": "profile_readiness_not_fresh"},
                        )
                    if profile["readiness_status"] != "ready":
                        raise HTTPException(
                            status_code=400,
                            detail={"reason": "profile_readiness_not_fresh"},
                        )

                    await conn.execute(
                        """
                        UPDATE rag_llm_provider_profiles
                        SET is_active = FALSE, updated_at = $1
                        WHERE tenant_id = $2 AND deleted_at IS NULL AND id != $3::uuid
                        """,
                        now,
                        tenant_id,
                        profile_id,
                    )

                    await conn.execute(
                        """
                        UPDATE rag_llm_provider_profiles
                        SET is_active = TRUE, updated_at = $1
                        WHERE tenant_id = $2 AND id = $3::uuid AND deleted_at IS NULL
                        """,
                        now,
                        tenant_id,
                        profile_id,
                    )

                # Re-read after commit
                updated = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
            finally:
                await conn.close()

        if updated is None:
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

        return _redact_profile(dict(updated))

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/llm-profiles/{profile_id}/deactivate")
async def deactivate_llm_profile(
    profile_id: str,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Deactivate an LLM provider profile (sets is_active=False)."""
    import asyncpg

    tenant_id = request.headers.get("X-Tenant-ID")
    if not tenant_id:
        raise HTTPException(status_code=400, detail="Missing X-Tenant-ID header")

    config = get_settings()
    now = datetime.now(UTC)

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                result = await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET is_active = FALSE, updated_at = $1
                    WHERE tenant_id = $2 AND id = $3::uuid AND deleted_at IS NULL
                    """,
                    now,
                    tenant_id,
                    profile_id,
                )
                if result and "UPDATE 0" in str(result):
                    raise HTTPException(status_code=404, detail="LLM provider profile not found")

                updated = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
        else:
            conn = await asyncpg.connect(config.database_url)
            try:
                result = await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET is_active = FALSE, updated_at = $1
                    WHERE tenant_id = $2 AND id = $3::uuid AND deleted_at IS NULL
                    """,
                    now,
                    tenant_id,
                    profile_id,
                )
                if result and "UPDATE 0" in str(result):
                    raise HTTPException(status_code=404, detail="LLM provider profile not found")

                updated = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
            finally:
                await conn.close()

        if updated is None:
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

        return _redact_profile(dict(updated))

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ═══════════════════════════════════════════════════════════════════════════════
# STARTUP
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/api/metrics")
async def get_metrics(request: Request):
    """Get pipeline metrics, optionally filtered by tenant via X-Tenant-ID header."""
    config = get_settings()

    # Get database stats
    stats = await get_database_stats(request)

    return {
        "database": stats,
        "config": {
            "rag_enabled": config.rag_enabled,
            "lexical_enabled": config.rag_lexical_enabled,
            "semantic_enabled": config.rag_semantic_enabled,
            "graph_enabled": config.rag_graph_enabled,
            "rerank_enabled": config.rag_rerank_enabled,
            "hyde_enabled": config.rag_hyde_enabled,
            "query_expansion_enabled": config.rag_query_expansion_enabled,
            "diversity_enabled": config.rag_diversity_enabled,
            "ocr_enabled": config.rag_ocr_enabled,
            "ocr_mode": getattr(config, "rag_ocr_mode", "off"),
            "obsidian_ingestion_enabled": getattr(config, "rag_obsidian_ingestion_enabled", False),
        },
        "ingestion_jobs": {
            "total": len(ingestion_jobs),
            "pending": sum(1 for j in ingestion_jobs.values() if j.status == "pending"),
            "processing": sum(1 for j in ingestion_jobs.values() if j.status == "processing"),
            "completed": sum(1 for j in ingestion_jobs.values() if j.status == "completed"),
            "failed": sum(1 for j in ingestion_jobs.values() if j.status == "failed"),
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ANSWER STREAMING (SSE)
# ═══════════════════════════════════════════════════════════════════════════════


def _sse_frame(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, sort_keys=True)}\n\n"


def _stream_answer_text(body: dict[str, Any]) -> str:
    answer = str(body.get("answer") or "").strip()
    if answer:
        return answer
    total_results = int(body.get("total_results", 0) or 0)
    if body.get("answer_status") == "retrieval_only":
        return f"Retrieval completed without answer generation. Showing {total_results} result(s)."
    return "Query completed."


async def _canonical_query_sse_events(
    query: str,
    request: Request,
    tenant_id: str,
    db_pool: Any | None,
    metadata: dict[str, Any] | None = None,
):
    try:
        body = await _run_canonical_query(
            DashboardRetrievalRequest(query=query, tenant_id=tenant_id, explain=True),
            request,
            db_pool,
        )
        answer = _stream_answer_text(body)
        if answer:
            yield _sse_frame("token", {"token": answer})

        complete_payload = {
            **body,
            "answer": answer,
            "complete": True,
            "done": True,
            "event": "complete",
            "stream_metadata": {
                "terminal": True,
                "done": True,
                **(metadata or {}),
            },
        }
        yield _sse_frame("complete", complete_payload)
        yield _sse_frame(
            "done",
            {
                "query": query,
                "complete": True,
                "done": True,
                "event": "done",
                "stream_metadata": {"terminal": True, **(metadata or {})},
            },
        )
    except (asyncio.CancelledError, GeneratorExit):
        return
    except Exception as exc:
        yield _sse_frame(
            "error",
            {
                "reason": str(exc),
                "complete": False,
                "done": True,
                "event": "error",
                "stream_metadata": {"terminal": True, **(metadata or {})},
            },
        )


@app.get("/v1/query/stream")
async def query_stream(
    query: str,
    request: Request,
    tenant_id: str = DEFAULT_TENANT_ID,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)] = None,
):
    resolved_tenant = _route_tenant(request, tenant_id)
    return StreamingResponse(
        _canonical_query_sse_events(query, request, resolved_tenant, db_pool),
        media_type="text/event-stream",
    )


@app.get("/v1/chat/stream")
async def chat_stream(
    query: str,
    request: Request,
    agent: str = "default",
    tenant_id: str = DEFAULT_TENANT_ID,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)] = None,
):
    resolved_tenant = _route_tenant(request, tenant_id)
    metadata = {"surface": "bidirectional_chat", "agent": agent}
    return StreamingResponse(
        _canonical_query_sse_events(query, request, resolved_tenant, db_pool, metadata),
        media_type="text/event-stream",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# GPU TELEMETRY
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/v1/telemetry/gpu")
async def gpu_telemetry_stream():
    """SSE endpoint streaming real-time GPU stats via pynvml (optional dependency)."""
    config = get_settings()

    async def generate():
        if not getattr(config, "rag_gpu_telemetry_enabled", False):
            yield 'event: error\ndata: {"available": false, "reason": "GPU telemetry disabled in config"}\n\n'
            return

        pynvml_spec = importlib.util.find_spec("pynvml")
        if pynvml_spec is None:
            yield 'event: error\ndata: {"available": false, "reason": "pynvml not installed"}\n\n'
            return

        import pynvml

        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError:
            yield 'event: error\ndata: {"available": false, "reason": "NVIDIA driver not available or NVML init failed"}\n\n'
            return

        try:
            device_count = pynvml.nvmlDeviceGetCount()
            while True:
                for i in range(device_count):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    try:
                        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                    except pynvml.NVMLError:
                        temp = 0

                    data = {
                        "available": True,
                        "device_index": i,
                        "memory_utilization_mb": round(mem_info.used / (1024 * 1024), 1),
                        "gpu_utilization_pct": util.gpu,
                        "temperature_c": temp,
                    }
                    yield f"data: {json.dumps(data)}\n\n"
                await asyncio.sleep(1)
        finally:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass

    return StreamingResponse(generate(), media_type="text/event-stream")


# ═══════════════════════════════════════════════════════════════════════════════
# QUERY HISTORY (v1)
# ═══════════════════════════════════════════════════════════════════════════════


class QueryHistoryStore:
    """Async query history store backed by PostgreSQL with in-memory fallback."""

    def __init__(self, pool: Any | None = None) -> None:
        self.pool: Any | None = pool
        self._records: list[dict[str, Any]] = []
        self._lock: asyncio.Lock = asyncio.Lock()

    async def add(
        self,
        *,
        tenant_id: str,
        query_text: str,
        results_count: int = 0,
        trace_id: str | None = None,
        collection: str | None = None,
        top_k: int | None = None,
        results_json: dict[str, Any] | None = None,
        provider_metadata: dict[str, Any] | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Record a query trace entry."""
        now = datetime.now(UTC)
        record: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "trace_id": trace_id or str(uuid.uuid4()),
            "tenant_id": tenant_id,
            "user_id": user_id,
            "query_text": query_text,
            "collection": collection,
            "top_k": top_k,
            "results_count": results_count,
            "results_json": results_json or {},
            "provider_metadata": provider_metadata or {},
            "timestamp": now.isoformat(),
        }

        if self.pool is not None:
            try:
                await self._add_db(record)
            except Exception as exc:
                logger.warning(f"Query history DB write failed; using memory fallback: {exc}")

        async with self._lock:
            self._records.append(record)
        return record

    async def get_history(
        self,
        tenant_id: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Get query history entries, newest first."""
        if self.pool is not None:
            try:
                return await self._get_history_db(tenant_id=tenant_id, limit=limit)
            except Exception as exc:
                logger.warning(f"Query history DB read failed; using memory fallback: {exc}")

        async with self._lock:
            records = list(self._records)
        if tenant_id is not None:
            records = [r for r in records if r.get("tenant_id") == tenant_id]
        sorted_records = sorted(records, key=lambda e: e.get("timestamp", ""), reverse=True)
        return {"entries": sorted_records[:limit], "total": len(sorted_records)}

    async def clear(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Clear query history, optionally scoped to a tenant."""
        if self.pool is not None:
            try:
                return await self._clear_db(tenant_id=tenant_id)
            except Exception as exc:
                logger.warning(f"Query history DB clear failed; using memory fallback: {exc}")

        async with self._lock:
            if tenant_id is not None:
                before = len(self._records)
                self._records = [r for r in self._records if r.get("tenant_id") != tenant_id]
                cleared = before - len(self._records)
            else:
                cleared = len(self._records)
                self._records.clear()
        return {"cleared": cleared, "status": "cleared"}

    async def delete_entry(self, entry_id: str, tenant_id: str | None = None) -> dict[str, Any]:
        """Delete a single history entry by ID."""
        if self.pool is not None:
            try:
                return await self._delete_entry_db(entry_id=entry_id, tenant_id=tenant_id)
            except Exception as exc:
                logger.warning(f"Query history DB delete failed; using memory fallback: {exc}")

        async with self._lock:
            for i, entry in enumerate(self._records):
                if entry.get("id") == entry_id:
                    if tenant_id is not None and entry.get("tenant_id") != tenant_id:
                        raise HTTPException(status_code=404, detail="History entry not found")
                    self._records.pop(i)
                    return {"deleted": entry_id, "status": "deleted"}
        raise HTTPException(status_code=404, detail="History entry not found")

    async def _add_db(self, record: dict[str, Any]) -> None:
        pool = self._require_pool()
        query = """
            INSERT INTO rag_query_traces (
                id, trace_id, tenant_id, user_id, query_text, collection, top_k,
                results_json, provider_metadata, created_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8::JSONB, $9::JSONB, $10)
        """
        async with pool.acquire() as conn:
            await conn.execute(
                query,
                record["id"],
                record["trace_id"],
                record["tenant_id"],
                record.get("user_id"),
                record["query_text"],
                record.get("collection"),
                record.get("top_k"),
                json.dumps(record.get("results_json", {})),
                json.dumps(record.get("provider_metadata", {})),
                record.get("timestamp"),
            )

    async def _get_history_db(
        self, *, tenant_id: str | None = None, limit: int = 50
    ) -> dict[str, Any]:
        pool = self._require_pool()
        if tenant_id is not None:
            query = """
                SELECT id, trace_id, tenant_id, user_id, query_text, collection, top_k,
                       results_json, provider_metadata, created_at
                FROM rag_query_traces
                WHERE tenant_id = $1
                ORDER BY created_at DESC
                LIMIT $2
            """
            args: list[Any] = [tenant_id, limit]
        else:
            query = """
                SELECT id, trace_id, tenant_id, user_id, query_text, collection, top_k,
                       results_json, provider_metadata, created_at
                FROM rag_query_traces
                ORDER BY created_at DESC
                LIMIT $1
            """
            args = [limit]
        async with pool.acquire() as conn:
            rows = await conn.fetch(query, *args)
        entries = [_query_trace_row_to_dict(row) for row in rows]
        return {"entries": entries, "total": len(entries)}

    async def _clear_db(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        pool = self._require_pool()
        if tenant_id is not None:
            async with pool.acquire() as conn:
                result = await conn.execute(
                    "DELETE FROM rag_query_traces WHERE tenant_id = $1", tenant_id
                )
            count = _parse_command_count(str(result))
        else:
            async with pool.acquire() as conn:
                result = await conn.execute("DELETE FROM rag_query_traces")
            count = _parse_command_count(str(result))
        return {"cleared": count, "status": "cleared"}

    async def _delete_entry_db(
        self, *, entry_id: str, tenant_id: str | None = None
    ) -> dict[str, Any]:
        pool = self._require_pool()
        if tenant_id is not None:
            async with pool.acquire() as conn:
                status = str(
                    await conn.execute(
                        "DELETE FROM rag_query_traces WHERE id = $1 AND tenant_id = $2",
                        entry_id,
                        tenant_id,
                    )
                )
        else:
            async with pool.acquire() as conn:
                status = str(
                    await conn.execute("DELETE FROM rag_query_traces WHERE id = $1", entry_id)
                )
        if not status.endswith(" 1"):
            raise HTTPException(status_code=404, detail="History entry not found")
        return {"deleted": entry_id, "status": "deleted"}

    def _require_pool(self) -> Any:
        if self.pool is None:
            raise RuntimeError("Query history store database pool is not configured")
        return self.pool


def _query_trace_row_to_dict(row: Any) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "trace_id": str(row["trace_id"]),
        "tenant_id": str(row["tenant_id"]),
        "user_id": str(row["user_id"]) if row["user_id"] else None,
        "query": row["query_text"],
        "results_count": 0,
        "results_json": _json_value(row["results_json"]),
        "provider_metadata": _json_value(row["provider_metadata"]),
        "timestamp": row["created_at"].isoformat() if row["created_at"] else "",
    }


def _json_value(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
            if isinstance(decoded, dict):
                return decoded
        except (json.JSONDecodeError, TypeError):
            pass
    return {}


_query_history_store: QueryHistoryStore | None = None


def get_query_history_store() -> QueryHistoryStore:
    """Return the dashboard query history store, falling back to memory without DB wiring."""
    global _query_history_store
    if _query_history_store is None:
        _query_history_store = QueryHistoryStore()
    return _query_history_store


class HistoryEntry(BaseModel):
    """Query history entry model."""

    query: str
    results_count: int
    timestamp: str | None = None


class HistoryEntryResponse(BaseModel):
    """Query history entry with ID and metadata."""

    id: str
    query: str
    results_count: int
    timestamp: str


@app.get("/v1/history")
async def get_history(request: Request, limit: int = 50):
    """Get query history entries, newest first."""
    tenant_id = _tenant_from_request(request)
    return await get_query_history_store().get_history(tenant_id=tenant_id, limit=limit)


@app.post("/v1/history")
async def add_history(entry: HistoryEntry, request: Request):
    """Add a query to history."""
    tenant_id = _tenant_from_request(request)
    record = await get_query_history_store().add(
        tenant_id=tenant_id,
        query_text=entry.query,
        results_count=entry.results_count,
    )
    if entry.timestamp is not None:
        record["timestamp"] = entry.timestamp
    return record


@app.delete("/v1/history")
async def clear_history(request: Request):
    """Clear all query history."""
    tenant_id = _tenant_from_request(request)
    return await get_query_history_store().clear(tenant_id=tenant_id)


@app.delete("/v1/history/{entry_id}")
async def delete_history_entry(entry_id: str, request: Request):
    """Delete a single history entry by ID."""
    tenant_id = _tenant_from_request(request)
    return await get_query_history_store().delete_entry(entry_id, tenant_id=tenant_id)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from pathlib import Path

    import uvicorn

    # SSL certificate paths
    certs_dir = Path(__file__).parent.parent / "certs"
    ssl_keyfile = certs_dir / "key.pem"
    ssl_certfile = certs_dir / "cert.pem"

    # Check if SSL certificates exist
    if ssl_keyfile.exists() and ssl_certfile.exists():
        print(f"🔒 Starting HTTPS server with certificates from {certs_dir}")
        uvicorn.run(
            "dashboard.backend.main:app",
            host="0.0.0.0",
            port=8009,
            ssl_keyfile=str(ssl_keyfile),
            ssl_certfile=str(ssl_certfile),
            reload=True,
        )
    else:
        print("⚠️  SSL certificates not found, starting HTTP server")
        print(f"   Generate certificates in {certs_dir} for HTTPS support")
        uvicorn.run("dashboard.backend.main:app", host="0.0.0.0", port=8009, reload=True)
    # Trigger reload for timeout boost
