"""
FastAPI backend for the RAG dashboard supporting:
- Multimodal file ingestion (PDF, DOCX, XLSX, CSV, images)
- OCR processing via Local Visual RAG API
- Triple-hybrid retrieval (lexical + semantic + graph)
- Configuration management
- Database browsing
- Metrics monitoring
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import inspect
import json
import logging
import math
import re
import shutil
import socket
import sys
import tempfile
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Any, NoReturn, Protocol, cast
from urllib.parse import urlparse, urlunparse

import asyncpg
import httpx
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic.alias_generators import to_camel

_DASHBOARD_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_DASHBOARD_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_PROJECT_ROOT))
if str(_DASHBOARD_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_PROJECT_ROOT / "src"))

from dashboard.backend import (  # noqa: E402
    _bootstrap,  # noqa: F401
    graph_runtime,
    ingestion_batches,
    ingestion_runtime,
    workforce_runtime,
)
from dashboard.backend.adversarial_runtime import (  # noqa: E402
    build_dashboard_adversarial_executor,
)
from dashboard.backend.auth_middleware import (  # noqa: E402
    current_dashboard_session,
    get_current_user,
    invalidate_dashboard_session,
    require_admin,
    verify_tenant_access,
)
from dashboard.backend.auth_middleware import (  # noqa: E402
    set_pool as set_auth_pool,
)
from dashboard.backend.chat_runtime import (  # noqa: E402
    DashboardChatRuntimeDeps,
    chat_stream_events,
)
from dashboard.backend.docker_runtime_api import (  # noqa: E402
    _operation_error_detail as _docker_runtime_operation_error_detail,
)
from dashboard.backend.docker_runtime_api import (  # noqa: E402
    build_docker_runtime_router,
)
from dashboard.backend.fact_review_runtime import (  # noqa: E402
    FactReviewRuntime,
    enrich_candidate_fact_review_payloads,
    review_candidate_fact_transition,
)
from dashboard.backend.graph_operations_runtime import build_graph_operations_context  # noqa: E402
from dashboard.backend.operational_status import build_operational_status_router  # noqa: E402
from dashboard.backend.request_limits import UploadBodyLimitMiddleware  # noqa: E402
from dashboard.backend.session_store import (  # noqa: E402
    DEFAULT_SESSION_TTL_SECONDS,
    SessionRecord,
    SessionStore,
    _parse_command_count,
)
from triple_hybrid_rag.agents.budgeted_provider import (  # noqa: E402
    BudgetedLLMProvider,
    TokenPricing,
)
from triple_hybrid_rag.agents.session_budget import (  # noqa: E402
    BUDGET_METADATA_KEY,  # noqa: E402
    BudgetSessionBinding,
    SessionBudgetError,
    resolve_budget_session,
)
from triple_hybrid_rag.analytics import (  # noqa: E402
    ANALYTICS_STATUS_COMPLETED,
    ANALYTICS_STATUS_FAILED,
    AnalyticsRunRepository,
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
from triple_hybrid_rag.analytics.repository import AnalyticsRunConflictError  # noqa: E402
from triple_hybrid_rag.api.adversarial import (  # noqa: E402
    AuthorizedAdversarialContext,
    build_adversarial_router,
)
from triple_hybrid_rag.api.agent_budget import (  # noqa: E402
    AuthorizedAgentBudgetContext,
    build_agent_budget_router,
)
from triple_hybrid_rag.api.agent_tools import (  # noqa: E402
    AuthorizedToolRegistryContext,
    build_agent_tools_router,
)
from triple_hybrid_rag.api.answer_filing import (  # noqa: E402
    AuthorizedAnswerFilingContext,
    build_answer_filing_router,
)
from triple_hybrid_rag.api.dual_platform import (  # noqa: E402
    AuthorizedDualPlatformContext,
    build_dual_platform_router,
)
from triple_hybrid_rag.api.governance import (  # noqa: E402
    AuthorizedGovernanceContext,
    build_governance_router,
)
from triple_hybrid_rag.api.graph_operations import (  # noqa: E402
    AuthorizedGraphOperationsContext,
    build_graph_operations_router,
    build_graph_write_queue_router,
)
from triple_hybrid_rag.api.human_review import (  # noqa: E402
    AuthorizedHumanReviewContext,
    build_human_review_router,
)
from triple_hybrid_rag.api.memory import (  # noqa: E402
    AuthorizedMemoryContext,
    build_memory_router,
)
from triple_hybrid_rag.api.observability import (  # noqa: E402
    AuthorizedObservabilityContext,
    build_observability_router,
)
from triple_hybrid_rag.api.orchestration import (  # noqa: E402
    AuthorizedOrchestrationContext,
    build_orchestration_router,
)
from triple_hybrid_rag.api.redaction import (  # noqa: E402
    AuthorizedRedactionContext,
    build_redaction_router,
)
from triple_hybrid_rag.api.structured_output import (  # noqa: E402
    AuthorizedStructuredOutputContext,
    build_structured_output_router,
)
from triple_hybrid_rag.api.vault_governance import (  # noqa: E402
    AuthorizedVaultGovernanceContext,
    build_vault_governance_router,
)
from triple_hybrid_rag.api.web import AuthorizedWebContext, build_web_router  # noqa: E402
from triple_hybrid_rag.api.web_monitoring import (  # noqa: E402
    AuthorizedWebMonitoringContext,
    build_web_monitoring_router,
    configured_changedetection_profiles,
)
from triple_hybrid_rag.api.workflows import (  # noqa: E402
    AuthorizedWorkflowControlContext,
    build_workflows_router,
)
from triple_hybrid_rag.api.workforce import (  # noqa: E402
    AuthorizedWorkforceContext,
    build_workforce_router,
)
from triple_hybrid_rag.auth.hashing import verify_password  # noqa: E402
from triple_hybrid_rag.auth.models import (  # noqa: E402
    AuthSession,
    LoginRequest,
    LoginResponse,
    TenantSummary,
    UserPublic,
    UserWithTenants,
)
from triple_hybrid_rag.auth.user_service import UserService  # noqa: E402
from triple_hybrid_rag.config import (  # noqa: E402
    ConfigAuditLogRecord,
    ConfigOverrideStore,
    RAGConfig,
    get_settings,
    normalize_local_vrag_api_base,
    reset_settings,
    should_verify_tls_for_url,
)
from triple_hybrid_rag.config_runtime import (  # noqa: E402
    RUNTIME_IMMUTABLE_CONFIG_KEYS,
    RuntimeConfigOverrideError,
    load_tenant_runtime_config_overrides,
)
from triple_hybrid_rag.core.chunker import HierarchicalChunker  # noqa: E402
from triple_hybrid_rag.core.embedder import get_embedder, reset_embedder  # noqa: E402
from triple_hybrid_rag.core.entity_extractor import (  # noqa: E402
    EntityRelationExtractor,
    GraphEntityStore,
)
from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder  # noqa: E402
from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR  # noqa: E402
from triple_hybrid_rag.core.local_vrag_reranker import LocalVisualRAGReranker  # noqa: E402
from triple_hybrid_rag.core.provider_readiness import (  # noqa: E402
    probe_provider_readiness,
)
from triple_hybrid_rag.core.rate_limiter import (  # noqa: E402
    PostgresRateLimiter,
    RateLimiter,
    RateLimitScope,
)
from triple_hybrid_rag.feedback import (  # noqa: E402
    DashboardFeedbackRepository,
    FeedbackSubmission,
    FeedbackValidationError,
    feedback_persistence_error,
)
from triple_hybrid_rag.graph.ontology_suggestions import (  # noqa: E402
    AsyncDBOntologySuggestionRepository,
    OntologySuggestion,
    OntologySuggestionLabelKind,
    OntologySuggestionStatus,
)
from triple_hybrid_rag.infrastructure.docker_runtime import (  # noqa: E402
    DockerRuntimeOperationError,
    get_docker_runtime_manager,
)
from triple_hybrid_rag.ingestion import service as ingestion_service  # noqa: E402
from triple_hybrid_rag.ingestion.loaders import DocumentLoader  # noqa: E402
from triple_hybrid_rag.mcp_adapter import MCPReadOnlyAdapter, MCPSessionClaims  # noqa: E402
from triple_hybrid_rag.policy import (  # noqa: E402
    SubjectContext,
    TenantPolicyError,
    TenantPolicyService,
)
from triple_hybrid_rag.prometheus_metrics import register_metrics  # noqa: E402
from triple_hybrid_rag.retrieval import service as retrieval_service  # noqa: E402
from triple_hybrid_rag.retrieval.caching import CacheConfig, QueryCache  # noqa: E402
from triple_hybrid_rag.tenant import TenantScopedPool, TenantService  # noqa: E402
from triple_hybrid_rag.types import ChildChunk, Modality, ParentChunk, SearchResult  # noqa: E402
from triple_hybrid_rag.workflow_controls import resolve_workflow_database  # noqa: E402
from triple_hybrid_rag.workflows import (  # noqa: E402
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowConflictError,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
)

htmx_router: Any
try:
    from dashboard.htmx.routes import htmx_router as htmx_router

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

_DASHBOARD_ALLOWED_ORIGINS = get_settings().rag_dashboard_allowed_origins
_DASHBOARD_EXPOSED_HEADERS = (
    "X-Request-ID",
    "Retry-After",
    "X-RateLimit-Limit",
    "X-RateLimit-Remaining",
    "X-RateLimit-Reset",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_DASHBOARD_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=_DASHBOARD_EXPOSED_HEADERS,
)

app.include_router(htmx_router) if _htmx_available else None  # htmx router not available (optional)

register_metrics(app, enabled=get_settings().rag_metrics_enabled)

logger = logging.getLogger(__name__)
MAX_REQUEST_BODY_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_REQUEST_BODY_BYTES = 26 * 1024 * 1024
app.add_middleware(UploadBodyLimitMiddleware, max_bytes=MAX_UPLOAD_REQUEST_BODY_BYTES)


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


def _add_security_headers(
    response: Response, request_id: str, *, allow_dashboard_frame: bool = False
) -> None:
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    frame_ancestors = "'self'" if allow_dashboard_frame else "'none'"
    if allow_dashboard_frame and _DASHBOARD_ALLOWED_ORIGINS:
        # CSP supports an explicit origin list; X-Frame-Options cannot express it.
        frame_ancestors = " ".join(("'self'", *_DASHBOARD_ALLOWED_ORIGINS))
        if "X-Frame-Options" in response.headers:
            del response.headers["X-Frame-Options"]
    else:
        response.headers["X-Frame-Options"] = "SAMEORIGIN" if allow_dashboard_frame else "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        f"frame-ancestors {frame_ancestors}"
    )


@app.middleware("http")
async def dashboard_rate_limit_middleware(request: Request, call_next):
    if request.method == "OPTIONS" or not request.url.path.startswith("/v1/"):
        return await call_next(request)
    try:
        tenant_id = await _rate_limit_authorized_tenant(request)
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    try:
        limiter = _dashboard_rate_limiter()
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    try:
        decision = await limiter.check_rate_limit(
            scope=_rate_limit_scope_from_request(request, tenant_id)
        )
    except Exception:
        logger.exception("dashboard_rate_limit_unavailable")
        return JSONResponse(
            status_code=503,
            content={"detail": {"reason": "rate_limit_unavailable"}},
        )
    if decision.is_exceeded:
        return JSONResponse(
            status_code=429,
            content={"detail": decision.to_response_metadata()},
            headers=decision.headers,
        )
    response = await call_next(request)
    await limiter.apply_rate_limit_headers(response.headers, decision)
    return response


@app.middleware("http")
async def dashboard_contract_middleware(request: Request, call_next):
    started = datetime.now(UTC)
    request_id = _valid_request_id(request.headers.get("X-Request-ID"))
    status_code = 500
    try:
        content_length = request.headers.get("content-length")
        origin = request.headers.get("origin")
        cookie_action = (
            bool(request.cookies.get("thr_session_id")) or request.url.path == "/api/auth/login"
        )
        same_origin = f"{request.url.scheme}://{request.url.netloc}"
        invalid_origin = origin is not None and origin not in (
            same_origin,
            *_DASHBOARD_ALLOWED_ORIGINS,
        )
        cross_site_without_origin = (
            origin is None and request.headers.get("sec-fetch-site") == "cross-site"
        )
        if (
            request.method not in {"GET", "HEAD", "OPTIONS"}
            and cookie_action
            and (invalid_origin or cross_site_without_origin)
        ):
            response = JSONResponse(
                status_code=403, content={"detail": {"reason": "untrusted_request_origin"}}
            )
        elif content_length and int(content_length) > (
            MAX_UPLOAD_REQUEST_BODY_BYTES
            if request.url.path == "/api/ingest/upload"
            else MAX_REQUEST_BODY_BYTES
        ):
            response = JSONResponse(
                status_code=413,
                content={
                    "detail": {
                        "reason": "request_body_too_large",
                        "max_bytes": (
                            MAX_UPLOAD_REQUEST_BODY_BYTES
                            if request.url.path == "/api/ingest/upload"
                            else MAX_REQUEST_BODY_BYTES
                        ),
                    }
                },
            )
        else:
            response = await call_next(request)
        status_code = response.status_code
        _add_security_headers(
            response,
            request_id,
            allow_dashboard_frame=request.url.path.startswith("/htmx/"),
        )
        # Early contract/rate responses do not reach the inner CORS middleware.
        # Apply the same immutable allowlist so clients can read their errors.
        if (
            origin is not None
            and origin in _DASHBOARD_ALLOWED_ORIGINS
            and "access-control-allow-origin" not in response.headers
        ):
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Expose-Headers"] = ", ".join(
                _DASHBOARD_EXPOSED_HEADERS
            )
            response.headers.add_vary_header("Origin")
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
    global _db_pool, _identity_pool, _workflow_pool
    config = get_settings()
    try:
        _db_pool = await asyncpg.create_pool(
            str(config.database_url),
            min_size=1,
            max_size=5,
        )
        set_auth_pool(_db_pool)
        session_store = get_session_store()
        if not session_store.uses_configured_backend:
            session_store.pool = _db_pool
        get_query_history_store().pool = _db_pool
        logger.info("Dashboard DB pool created (%s)", _redact_database_url(config.database_url))
        if ingestion_runtime.dashboard_ingestion_recovery_enabled(
            _dashboard_ingestion_runtime_deps()
        ):
            _start_dashboard_ingestion_recovery_loop(_db_pool)
    except Exception:
        _db_pool = None
        set_auth_pool(None)
        logger.warning("Dashboard DB pool unavailable — running degraded")

    workflow_resolution = resolve_workflow_database(config)
    if workflow_resolution.separate_database_configured:
        try:
            _workflow_pool = await asyncpg.create_pool(
                workflow_resolution.value,
                min_size=1,
                max_size=3,
            )
            logger.info("Dashboard workflow DB pool created (%s)", workflow_resolution.redacted_url)
        except Exception:
            _workflow_pool = None
            logger.warning("Dashboard workflow DB pool unavailable — agent jobs disabled")
    else:
        _workflow_pool = None

    identity_url = _identity_database_url(config)
    if identity_url:
        try:
            _identity_pool = await asyncpg.create_pool(str(identity_url), min_size=1, max_size=2)
            logger.info(
                "Dashboard identity DB pool created (%s)", _redact_database_url(identity_url)
            )
        except Exception:
            _identity_pool = None
            logger.warning("Dashboard identity DB pool unavailable — identity mutations disabled")
    else:
        _identity_pool = None


@app.on_event("shutdown")
async def shutdown_event():
    global _db_pool, _identity_pool, _workflow_pool
    await _stop_dashboard_ingestion_background_tasks()
    if _session_store is not None and _session_store.uses_configured_backend:
        close = getattr(_session_store.persistent_backend, "close", None)
        if close is not None:
            maybe_awaitable = close()
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
    if _db_pool is not None:
        await _db_pool.close()
        _db_pool = None
        set_auth_pool(None)
    if _identity_pool is not None:
        await _identity_pool.close()
        _identity_pool = None
    if _workflow_pool is not None:
        await _workflow_pool.close()
        _workflow_pool = None


# ═══════════════════════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════════════════════


class ConfigUpdate(BaseModel):
    """Configuration update request."""

    updates: dict[str, Any]


class ConfigResetRequest(BaseModel):
    """Configuration reset request."""

    model_config = ConfigDict(extra="forbid")

    keys: list[str] = []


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
    tenant_id: str
    status: str  # pending, processing, completed, failed
    file_name: str
    file_type: str
    progress: float
    stages: list[IngestionStage]
    result: dict[str, Any] | None = None
    accepted_metadata: dict[str, Any] = Field(default_factory=dict)
    terminal_result: dict[str, Any] | None = None
    current_stage: str | None = None
    counters: dict[str, Any] = Field(default_factory=dict)
    attempt: int = 0
    heartbeat_at: str | None = None
    completed_at: str | None = None
    content_status: str = "pending"
    extraction_status: str = "pending"
    graph_status: str = "pending"
    error: str | None = None
    entity_extraction_status: str | None = None
    entity_extraction_result: dict[str, Any] | None = None
    entity_extraction_error: str | None = None
    created_at: str
    updated_at: str


def _public_dashboard_ingestion_status(status: Any) -> str:
    return {"running": "processing", "cancelled": "failed"}.get(str(status), str(status))


def _durable_dashboard_ingestion_status(status: Any) -> str:
    public_status = str(status)
    return "running" if public_status == "processing" else public_status


def _dashboard_ingestion_job_row_to_model(row: Any) -> IngestionJob:
    payload = _json_value(_row_get(row, "payload", {}) or {})
    metadata = _json_value(_row_get(row, "metadata", {}) or {})
    result = metadata.get("result") or {}
    terminal = _row_get(row, "status") in {"completed", "failed", "cancelled"}
    extraction_status = (
        metadata.get("extraction_status")
        or metadata.get("entity_extraction_status")
        or result.get("entity_extraction_status")
        or ("unknown" if terminal else "pending")
    )
    graph_status = (
        metadata.get("graph_status")
        or result.get("graph_status")
        or ("disabled" if extraction_status == "skipped" else "unknown" if terminal else "pending")
    )
    tenant_id = _require_stored_tenant_id(row, resource="dashboard_ingestion_job")
    return IngestionJob(
        job_id=str(_row_get(row, "job_id")),
        tenant_id=tenant_id,
        status=_public_dashboard_ingestion_status(_row_get(row, "status")),
        file_name=str(payload.get("file_name", "")),
        file_type=str(payload.get("file_type", "")),
        progress=float(metadata.get("progress", 0.0)),
        stages=[
            stage if isinstance(stage, IngestionStage) else IngestionStage(**stage)
            for stage in metadata.get("stages", [])
        ],
        result=metadata.get("result"),
        accepted_metadata=metadata.get("accepted_metadata")
        or {
            key: value
            for key, value in (metadata.get("result") or {}).items()
            if key in {"durable_file_path", "canonical_source_uri", "file_sha256", "collection"}
        },
        terminal_result=metadata.get("terminal_result")
        or (metadata.get("result") if _row_get(row, "status") == "completed" else None),
        current_stage=metadata.get("current_stage") or _row_get(row, "active_step"),
        counters=metadata.get("counters") or {},
        attempt=int(_row_get(row, "attempt", metadata.get("attempt", 0)) or 0),
        heartbeat_at=_iso_or_none(_row_get(row, "last_heartbeat_at"))
        or metadata.get("heartbeat_at"),
        completed_at=metadata.get("completed_at"),
        content_status=metadata.get(
            "content_status", "ready" if _row_get(row, "status") == "completed" else "pending"
        ),
        extraction_status=extraction_status,
        graph_status=graph_status,
        error=_row_get(row, "error"),
        entity_extraction_status=metadata.get("entity_extraction_status"),
        entity_extraction_result=metadata.get("entity_extraction_result"),
        entity_extraction_error=metadata.get("entity_extraction_error"),
        created_at=_iso_or_none(_row_get(row, "created_at")) or "",
        updated_at=_iso_or_none(_row_get(row, "updated_at")) or "",
    )


async def _persist_dashboard_ingestion_job(
    pool: Any,
    *,
    tenant_id: str,
    job: IngestionJob,
    expected_lease_owner: str | None = None,
) -> None:
    if job.tenant_id != tenant_id:
        raise ValueError("dashboard ingestion job tenant_id does not match persistence tenant")
    payload = {
        "file_name": job.file_name,
        "file_type": job.file_type,
        "name": job.accepted_metadata.get("original_filename", job.file_name),
        **{
            key: value
            for key, value in job.accepted_metadata.items()
            if key
            in {"batch_id", "client_file_id", "relative_path", "file_sha256", "collection", "size"}
        },
    }
    metadata = {
        "progress": job.progress,
        "stages": [stage.model_dump() for stage in job.stages],
        "result": job.result,
        "entity_extraction_status": job.entity_extraction_status,
        "entity_extraction_result": job.entity_extraction_result,
        "entity_extraction_error": job.entity_extraction_error,
        "dashboard_job": job.model_dump(mode="json"),
        "canonical_job_id": _dashboard_ingestion_canonical_job_id(job.job_id),
        "canonical_child_job_id": _dashboard_ingestion_canonical_job_id(job.job_id),
        **job.model_dump(
            mode="json",
            include={
                "accepted_metadata",
                "terminal_result",
                "current_stage",
                "counters",
                "attempt",
                "heartbeat_at",
                "completed_at",
                "content_status",
                "extraction_status",
                "graph_status",
            },
        ),
    }
    async with pool.acquire() as conn:
        if expected_lease_owner is None:
            await conn.execute(
                """
                INSERT INTO rag_workflow_jobs (
                    job_id, tenant_id, workflow_name, status, active_step, completed_steps,
                    payload, metadata, error
                ) VALUES ($1,$2,$3,$4,$5,$6::jsonb,$7::jsonb,$8::jsonb,$9)
                ON CONFLICT (tenant_id, job_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    active_step = EXCLUDED.active_step,
                    completed_steps = EXCLUDED.completed_steps,
                    payload = EXCLUDED.payload,
                    metadata = EXCLUDED.metadata,
                    error = EXCLUDED.error,
                    updated_at = CURRENT_TIMESTAMP
                """,
                job.job_id,
                tenant_id,
                DASHBOARD_INGESTION_WORKFLOW_NAME,
                _durable_dashboard_ingestion_status(job.status),
                job.current_stage,
                json.dumps([stage.name for stage in job.stages if stage.status == "completed"]),
                json.dumps(payload),
                json.dumps(metadata),
                job.error,
            )
            return
        command = await conn.execute(
            """
            UPDATE rag_workflow_jobs
            SET status = $4,
                payload = $5::jsonb,
                metadata = $6::jsonb,
                error = $7,
                active_step = $10,
                completed_steps = $11::jsonb,
                checkpoint_version = checkpoint_version + 1,
                updated_at = CURRENT_TIMESTAMP
            WHERE tenant_id = $1
              AND job_id = $2
              AND workflow_name = $3
              AND lease_owner = $8
              AND lease_expires_at > CURRENT_TIMESTAMP
              AND status = ANY($9::text[])
            """,
            tenant_id,
            job.job_id,
            DASHBOARD_INGESTION_WORKFLOW_NAME,
            _durable_dashboard_ingestion_status(job.status),
            json.dumps(payload),
            json.dumps(metadata),
            job.error,
            expected_lease_owner,
            list(DASHBOARD_INGESTION_RECOVERABLE_STATUSES),
            job.current_stage,
            json.dumps([stage.name for stage in job.stages if stage.status == "completed"]),
        )
    if command != "UPDATE 1":
        raise DashboardIngestionLeaseLostError(
            "Dashboard ingestion parent lease was lost before persistence"
        )


async def _load_dashboard_ingestion_job(
    pool: Any,
    *,
    tenant_id: str,
    job_id: str,
) -> IngestionJob | None:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT job_id, tenant_id, workflow_name, status, payload, metadata, error,
                   created_at, updated_at, active_step, last_heartbeat_at
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2 AND workflow_name = $3
            """,
            tenant_id,
            job_id,
            "dashboard_ingestion",
        )
    return _dashboard_ingestion_job_row_to_model(row) if row is not None else None


async def _list_dashboard_ingestion_jobs(
    pool: Any,
    *,
    tenant_id: str,
) -> list[IngestionJob]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT job_id, tenant_id, workflow_name, status, payload, metadata, error,
                   created_at, updated_at, active_step, last_heartbeat_at
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND workflow_name = $2
            ORDER BY created_at DESC
            """,
            tenant_id,
            "dashboard_ingestion",
        )
    return [_dashboard_ingestion_job_row_to_model(row) for row in rows]


def _get_runtime_settings() -> RAGConfig:
    return get_settings()


async def _persist_dashboard_ingestion_job_update(
    tenant_id: str,
    job: IngestionJob,
    *,
    expected_lease_owner: str | None = None,
) -> None:
    raw_pool = await _resolve_db_pool()
    scoped_pool = _content_pool_for_tenant(raw_pool, tenant_id)
    if scoped_pool is not None and hasattr(scoped_pool, "acquire"):
        await _persist_dashboard_ingestion_job(
            scoped_pool,
            tenant_id=tenant_id,
            job=job,
            expected_lease_owner=expected_lease_owner,
        )


DASHBOARD_INGESTION_WORKFLOW_NAME = ingestion_runtime.DASHBOARD_INGESTION_WORKFLOW_NAME
DASHBOARD_INGESTION_RECOVERABLE_STATUSES = (
    ingestion_runtime.DASHBOARD_INGESTION_RECOVERABLE_STATUSES
)
DASHBOARD_INGESTION_RECOVERY_LIMIT = ingestion_runtime.DASHBOARD_INGESTION_RECOVERY_LIMIT
DashboardIngestionLeaseLostError = ingestion_runtime.DashboardIngestionLeaseLostError
_dashboard_ingestion_canonical_job_id = ingestion_runtime.dashboard_ingestion_canonical_job_id
_dashboard_ingestion_recovery_file_hash = ingestion_runtime.dashboard_ingestion_recovery_file_hash


def _dashboard_ingestion_runtime_deps() -> ingestion_runtime.DashboardIngestionRuntimeDeps:
    return ingestion_runtime.DashboardIngestionRuntimeDeps(
        app=app,
        logger=logger,
        document_storage_dir=DOCUMENT_STORAGE_DIR,
        ingestion_jobs=ingestion_jobs,
        db_pool_getter=lambda: _db_pool,
        run_ingestion=run_ingestion,
        content_pool_for_tenant=_content_pool_for_tenant,
        row_get=_row_get,
        row_to_job=_dashboard_ingestion_job_row_to_model,
        persist_job=_persist_dashboard_ingestion_job_update,
    )


def _dashboard_ingestion_workflow_store(pool: Any) -> AsyncDBWorkflowJobStore:
    return ingestion_runtime.dashboard_ingestion_workflow_store(
        _dashboard_ingestion_runtime_deps(), pool
    )


async def _schedule_dashboard_ingestion_job(
    pool: Any | None,
    job: IngestionJob,
    file_path: Path,
    *,
    source_uri: str | None = None,
    lease_owner: str | None = None,
    lease_ttl: timedelta | None = None,
) -> bool:
    return await ingestion_runtime.schedule_dashboard_ingestion_job(
        _dashboard_ingestion_runtime_deps(),
        pool,
        job,
        file_path,
        source_uri=source_uri,
        lease_owner=lease_owner,
        lease_ttl=lease_ttl,
    )


async def _recover_dashboard_ingestion_jobs(
    pool: Any | None,
    *,
    limit: int = DASHBOARD_INGESTION_RECOVERY_LIMIT,
) -> int:
    return await ingestion_runtime.recover_dashboard_ingestion_jobs(
        _dashboard_ingestion_runtime_deps(), pool, limit=limit
    )


def _start_dashboard_ingestion_recovery_loop(pool: Any | None) -> None:
    ingestion_runtime.start_dashboard_ingestion_recovery_loop(
        _dashboard_ingestion_runtime_deps(), pool
    )


async def _stop_dashboard_ingestion_background_tasks() -> None:
    await ingestion_runtime.stop_dashboard_ingestion_background_tasks(
        _dashboard_ingestion_runtime_deps()
    )


async def _submit_dashboard_ingestion_workflow(
    pool: Any,
    *,
    tenant_id: str,
    job: IngestionJob,
) -> None:
    """Best-effort optional workflow submission while preserving DB fallback state."""

    config = _get_runtime_settings()
    if getattr(config, "rag_workflow_provider", "db") != "temporal":
        return
    try:
        import triple_hybrid_rag.providers as providers

        provider = providers.create_workflow_provider(
            provider_name="temporal",
            config=config,
            metadata={"pool": pool},
        )
        submit = getattr(provider, "submit_workflow", None)
        if submit is not None:
            await submit(
                "dashboard_ingestion",
                {"file_name": job.file_name, "file_type": job.file_type},
                tenant_id=tenant_id,
                job_id=job.job_id,
            )
    except Exception as exc:
        logger.warning("Dashboard Temporal submission failed; keeping DB fallback job: %s", exc)


async def _run_entity_extraction(
    job_id: str,
    chunks: list[Any],
    tenant_id: str,
    document_id: str,
    config: Any,
) -> None:
    job = ingestion_jobs.get(job_id)
    if job is None:
        return
    service = ingestion_service.CanonicalIngestionService(config=config, pool=_db_pool)
    try:
        chunk_ids = [
            str(chunk_id)
            for chunk_id in (
                getattr(chunk, "id", None) or _row_get(chunk, "id") or _row_get(chunk, "chunk_id")
                for chunk in chunks
            )
            if chunk_id is not None
        ]
        outcome = await service.repair_entity_extraction(
            tenant_id=tenant_id,
            document_id=document_id,
            chunk_ids=chunk_ids or None,
            job_id=job_id,
        )
        job.entity_extraction_status = str(outcome.get("status", "completed"))
        job.entity_extraction_result = outcome.get("result")
        job.entity_extraction_error = outcome.get("error")
        job.updated_at = datetime.utcnow().isoformat()
    except Exception as exc:
        job.entity_extraction_status = "failed"
        job.entity_extraction_error = str(exc)
        job.updated_at = datetime.utcnow().isoformat()
    finally:
        close = getattr(service, "close", None)
        if close is not None:
            await close()
    pool = _db_pool
    if pool is not None:
        await _persist_dashboard_ingestion_job(pool, tenant_id=tenant_id, job=job)


# ── Request models for v1 endpoints (replacing raw request.json()) ──────────


class ObsidianSyncRequest(BaseModel):
    vault_path: str = ""
    vault_id: str | None = None
    vault_name: str | None = None
    files: list[dict[str, Any]] = []


class WikiExportRequest(BaseModel):
    collection: str | None = None


class FeedCoordinatorApiRequest(BaseModel):
    feed_urls: list[str] = Field(default_factory=list, max_length=50)
    gdelt_query: str = Field(default="", max_length=500)
    bluesky_topics: list[str] = Field(default_factory=list, max_length=50)
    markets_query: str = Field(default="", max_length=500)
    markets_source: str = Field(default="all", max_length=80)
    markets_limit: int = Field(default=20, ge=1, le=100)
    collection: str = Field(default="feeds", min_length=1, max_length=120)


class FeedbackRequest(BaseModel):
    trace_id: str | None = None
    subject: str | None = None
    target_kind: str | None = None
    target_id: str | None = None
    rating: int | None = None
    outcome: str | None = None
    tags: list[str] = []
    comment: str = ""


def _dashboard_feedback_persistence_error(exc: Exception) -> dict[str, str]:
    return feedback_persistence_error(exc).to_dict()


class ReviewApproveRequest(BaseModel):
    reason: str | None = None
    override_reason: str | None = None
    expected_status: str | None = None
    expected_fingerprint: str | None = None


class ReviewRejectRequest(BaseModel):
    reason: str | None = None
    expected_status: str | None = None
    expected_fingerprint: str | None = None


class ReviewPromoteRequest(BaseModel):
    reason: str | None = None
    expected_status: str | None = None
    expected_fingerprint: str | None = None


class ReviewSupersedeRequest(BaseModel):
    reason: str | None = None
    supersedes_fact_id: str | None = None


class ReviewDecideRequest(BaseModel):
    fact_id: str = ""
    decision: str = ""
    reason: str | None = None
    override_reason: str | None = None
    expected_fingerprint: str | None = None


# In-memory job storage (for demo - use Redis in production)
ingestion_jobs: dict[str, IngestionJob] = {}


class DashboardDBConnection(Protocol):
    async def execute(self, query: str, *args: Any) -> Any: ...

    async def fetch(self, query: str, *args: Any) -> list[Any]: ...

    async def fetchrow(self, query: str, *args: Any) -> Any | None: ...


class DashboardDBPool(Protocol):
    def acquire(self) -> AbstractAsyncContextManager[DashboardDBConnection]: ...


_runtime_config_overrides: dict[str, Any] = {}
_config_override_store = ConfigOverrideStore()
_runtime_config_lock = asyncio.Lock()
_policy_service: Any = None
SUPPORTED_UPLOAD_FORMATS = (
    "pdf",
    "docx",
    "xlsx",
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
    subject: SubjectContext | None = None


class ProviderReadinessRequest(BaseModel):
    provider_kind: str
    provider_name: str | None = None
    collection: str | None = None
    endpoint_url: str | None = None
    api_key: str | None = None
    expected_dimensions: int | None = None


def _contains_boolean_value(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, list | tuple):
        return any(_contains_boolean_value(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_boolean_value(item) for item in value.values())
    return False


class MonteCarloAnalyticsRequest(BaseModel):
    initial_value: float = Field(default=1.0, gt=0.0)
    drift: float = 0.05
    volatility: float = Field(default=0.2, ge=0.0)
    time_horizon: float = Field(default=1.0, gt=0.0)
    steps: int = Field(default=252, ge=1, le=10_000)
    path_count: int = Field(default=1_000, ge=1, le=100_000)
    seed: int = Field(default=42, ge=0)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    histogram_bins: int = Field(default=50, ge=1, le=500)

    @field_validator("steps", "path_count", "seed", "histogram_bins", mode="before")
    @classmethod
    def _reject_boolean_integer_fields(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("integer fields must not be boolean")
        return value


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

    @field_validator("payoff_matrix_row", "payoff_matrix_col", mode="before")
    @classmethod
    def _reject_boolean_payoff_values(cls, value: Any) -> Any:
        if _contains_boolean_value(value):
            raise ValueError("payoff matrices must not contain boolean values")
        return value


class EvidenceChainHopAnalyticsRequest(BaseModel):
    source_id: str = Field(min_length=1, max_length=240)
    target_id: str = Field(min_length=1, max_length=240)
    relation_type: str = Field(default="supports", min_length=1, max_length=120)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence_id: str | None = Field(default=None, max_length=240)
    sequence: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceChainConfidenceAnalyticsRequest(BaseModel):
    root_id: str = Field(min_length=1, max_length=240)
    target_id: str = Field(min_length=1, max_length=240)
    hops: list[EvidenceChainHopAnalyticsRequest] = Field(default_factory=list)
    per_hop_decay: float = Field(default=0.85, ge=0.0, le=1.0)
    empty_chain_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    chain_id: str | None = Field(default=None, max_length=240)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BrierCalibrationAnalyticsRequest(BaseModel):
    agent_predictions: dict[str, list[float]] = Field(default_factory=dict)
    outcomes: list[int] = Field(default_factory=list)
    historical_data: dict[str, dict[str, list[float]]] = Field(default_factory=dict)
    monthly_outcomes: dict[str, list[int]] = Field(default_factory=dict)
    guardrail_threshold: float = Field(default=0.20, gt=0.0, le=0.5)
    include_monthly_evolution: bool = True
    include_correction_multipliers: bool = True
    agent_weights: dict[str, float] = Field(default_factory=dict)
    dimension_weights: dict[str, dict[str, float]] = Field(default_factory=dict)
    prediction_dimensions: list[str] = Field(default_factory=list)
    prediction_references: list[str] = Field(default_factory=list)


# Backward-compatible deterministic analytics contracts used by focused tests.
# These aliases intentionally do not register additional production routes.
NetworkEdgeRequest = AnalyticsEdge
NetworkCentralityRequest = CentralityAnalyticsRequest
MonteCarloRequest = MonteCarloAnalyticsRequest
TailRiskRequest = TailRiskAnalyticsRequest
RegimeDetectionRequest = RegimeAnalyticsRequest
InformationTheoryRequest = InformationMetricsAnalyticsRequest
GameTheoryRequest = GameTheoryAnalyticsRequest

ANALYTICS_FUNCTION_VERSION = "v1"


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


class ResetUserPasswordRequest(BaseModel):
    """Request body for admin password reset."""

    password: str = Field(
        min_length=8,
        max_length=128,
        description="New plaintext password (validated server-side, never logged)",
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

    Tests and offline dashboard clients may supply a stable session ID; if omitted,
    the server generates one.
    """

    session_id: str | None = None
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


class CurrentTenantSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    current_tenant: str = Field(min_length=1)


class UpdateCurrentSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: CurrentTenantSelection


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
_identity_pool: Any | None = None
_workflow_pool: Any | None = None
_mcp_http_mounted = False


def _selected_session_state_backend(config: RAGConfig) -> str:
    return str(getattr(config, "rag_session_state_backend", "memory") or "memory").strip().lower()


def get_session_store() -> SessionStore:
    """Return the dashboard session store selected from runtime configuration."""

    global _session_store
    if _session_store is None:
        config = get_settings()
        selected_backend = _selected_session_state_backend(config)
        if selected_backend in {"", "none", "disabled", "memory"}:
            _session_store = SessionStore()
        elif selected_backend in {"sqlite", "supabase"}:
            try:
                from triple_hybrid_rag.session_backends import (  # noqa: PLC0415
                    SessionBackendConfigurationError,
                    create_session_store,
                )

                if selected_backend == "supabase":
                    if not getattr(config, "rag_session_state_supabase_url", "") or not getattr(
                        config, "rag_session_state_supabase_key", ""
                    ):
                        raise SessionBackendConfigurationError(
                            "Supabase session backend requires "
                            "rag_session_state_supabase_url and "
                            "rag_session_state_supabase_key"
                        )
                    importlib.import_module("supabase")
                persistent_backend = create_session_store(
                    config, backend=selected_backend, persist_required=True
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "reason": "session_backend_unavailable",
                        "backend": selected_backend,
                        "message": str(exc),
                    },
                ) from None
            _session_store = SessionStore(
                persistent_backend=persistent_backend,
                persistence_name=selected_backend,
                allow_memory_fallback=False,
            )
        else:
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "session_backend_unavailable",
                    "backend": selected_backend,
                    "message": f"Unsupported session backend: {selected_backend!r}",
                },
            )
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
    store = get_session_store()
    if store.has_persistent_storage:
        persistence_name = store.persistence_name
        if persistence_name == "postgres":
            persistence_name = "database"
        next_metadata.setdefault("persistence", persistence_name)
        next_metadata.setdefault("persistence_degraded", False)
    else:
        next_metadata.setdefault("persistence", "memory")
        next_metadata.setdefault("persistence_degraded", True)
    return next_metadata


RESERVED_BUDGET_SESSION_METADATA_KEY = "agent_budget_session"
RESERVED_BUDGET_SESSION_ID_PREFIX = "budget:"
_RESERVED_SESSION_METADATA_KEYS = frozenset(
    {BUDGET_METADATA_KEY, RESERVED_BUDGET_SESSION_METADATA_KEY}
)


def _session_metadata_contains_reserved_budget_key(metadata: Mapping[str, Any] | None) -> bool:
    return bool(metadata and any(key in metadata for key in _RESERVED_SESSION_METADATA_KEYS))


def _is_reserved_budget_session(record: SessionRecord) -> bool:
    return record.session_id.startswith(RESERVED_BUDGET_SESSION_ID_PREFIX) or (
        RESERVED_BUDGET_SESSION_METADATA_KEY in record.metadata
    )


def _reject_reserved_session_api_access(action: str) -> None:
    raise HTTPException(
        status_code=403,
        detail={
            "reason": "reserved_agent_budget_session",
            "action": action,
            "message": "Agent budget sessions are managed by the budget service",
        },
    )


def _ensure_public_session_payload_allowed(
    *, session_id: str | None, metadata: Mapping[str, Any] | None, action: str
) -> None:
    if (session_id and session_id.startswith(RESERVED_BUDGET_SESSION_ID_PREFIX)) or (
        _session_metadata_contains_reserved_budget_key(metadata)
    ):
        _reject_reserved_session_api_access(action)


def _ensure_public_session_record_mutable(
    record: SessionRecord, *, request: Request, action: str
) -> None:
    if _is_reserved_budget_session(record):
        _reject_reserved_session_api_access(action)
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is None or bool(getattr(user, "is_admin", False)):
        return
    roles = {str(role).lower() for role in getattr(user, "roles", ())}
    if roles.intersection({"admin", "owner"}):
        return
    allowed_subjects = {
        str(value)
        for value in (getattr(user, "user_id", None), getattr(user, "email", None))
        if value
    }
    if allowed_subjects and record.subject_id not in allowed_subjects:
        raise HTTPException(
            status_code=403,
            detail={
                "reason": "session_subject_not_allowed",
                "action": action,
                "message": "Session belongs to a different authenticated subject",
            },
        )


def _set_session_cookie(
    response: Response, record: SessionRecord, request: Request | None = None
) -> None:
    max_age = DEFAULT_SESSION_TTL_SECONDS
    if record.expires_at is not None:
        expires_in = int((record.expires_at - datetime.now(UTC)).total_seconds())
        max_age = max(0, expires_in)
    response.set_cookie(
        key=SESSION_COOKIE,
        value=record.session_id,
        path="/",
        samesite="lax",
        httponly=True,
        secure=request is not None and request.url.scheme == "https",
        max_age=max_age,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# AUTH ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

_LOGIN_FAIL_DETAIL = "Invalid email or password"


def _auth_set_session_cookie(
    response: Response, session_id: str, request: Request | None = None
) -> None:
    response.set_cookie(
        key="thr_session_id",
        value=session_id,
        path="/",
        samesite="lax",
        httponly=True,
        secure=request is not None and request.url.scheme == "https",
        max_age=DEFAULT_SESSION_TTL_SECONDS,
    )


@app.post("/api/auth/login")
async def login(body: LoginRequest, response: Response, request: Request):
    """Authenticate a user and create a session."""
    conn: asyncpg.Connection | None = None
    try:
        conn = await asyncpg.connect(str(get_settings().database_url))
    except Exception as exc:
        logger.error("auth login db connect failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable") from None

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
            transaction = conn.transaction()
            if inspect.isawaitable(transaction):
                transaction = await transaction
            if hasattr(transaction, "__aenter__") and hasattr(transaction, "__aexit__"):
                async with transaction:
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", "default")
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
            else:
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", "default")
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
            raise HTTPException(status_code=503, detail="Database unavailable") from None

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

        _auth_set_session_cookie(response, session_id, request)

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
        raise HTTPException(status_code=503, detail="Database unavailable") from None
    finally:
        try:
            await conn.close()
        except HTTPException:
            raise
        except Exception:
            pass


@app.post("/api/auth/logout")
async def logout(
    request: Request,
    response: Response,
    _user: AuthSession = Depends(get_current_user),  # noqa: B008
):
    """Invalidate the current session."""
    session_id = request.cookies.get("thr_session_id")
    if not session_id:
        raise HTTPException(status_code=401, detail="Not authenticated")

    await invalidate_dashboard_session(_user)

    response.delete_cookie(key="thr_session_id", path="/")
    response.delete_cookie(key="thr_session_id", path="/api")
    return {"status": "logged_out"}


@app.get("/api/auth/me")
async def me(user: AuthSession = Depends(get_current_user)):  # noqa: B008
    """Return the current authenticated user's profile and tenant list."""
    conn: asyncpg.Connection | None = None
    try:
        conn = await asyncpg.connect(str(get_settings().database_url))
    except Exception as exc:
        logger.error("auth me db connect failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable") from None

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
        raise HTTPException(status_code=503, detail="Database unavailable") from None
    finally:
        try:
            await conn.close()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
# SESSION ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════


@app.post("/api/sessions", status_code=201)
async def create_session(body: CreateSessionRequest, request: Request, response: Response):
    _ensure_public_session_payload_allowed(
        session_id=body.session_id, metadata=body.metadata, action="create"
    )
    tenant_id = await _authorized_session_tenant(request, fallback=body.tenant_id)
    session = await get_session_store().create(
        session_id=body.session_id,
        tenant_id=tenant_id,
        subject_id=body.subject_id,
        state=body.state,
        metadata=_session_persistence_metadata(body.metadata),
        ttl_seconds=body.ttl_seconds,
    )
    if SESSION_COOKIE not in request.cookies:
        _set_session_cookie(response, session, request)
    return _session_response(session)


async def _authorized_session_tenant(request: Request, *, fallback: str = DEFAULT_TENANT_ID) -> str:
    return await _authorized_route_tenant(request, fallback=fallback, pool=_db_pool)


@app.get("/api/session/current")
async def get_current_session(user: AuthSession = Depends(get_current_user)):  # noqa: B008
    """Read tenant selection from the verified login session, independently of selectors."""
    return _session_response(await current_dashboard_session(user))


@app.patch("/api/session/current")
async def update_current_session(
    body: UpdateCurrentSessionRequest,
    user: AuthSession = Depends(get_current_user),  # noqa: B008
):
    """Persist a membership-validated tenant selection on the existing login session."""
    return _session_response(
        await current_dashboard_session(user, selected_tenant=body.state.current_tenant)
    )


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str, request: Request):
    tenant_id = await _authorized_session_tenant(request)
    session = await get_session_store().get(session_id, tenant_id=tenant_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if _is_reserved_budget_session(session):
        _reject_reserved_session_api_access("read")
    return _session_response(session)


@app.patch("/api/sessions/{session_id}")
async def update_session(session_id: str, body: UpdateSessionRequest, request: Request):
    _ensure_public_session_payload_allowed(session_id=None, metadata=body.metadata, action="update")
    tenant_id = await _authorized_session_tenant(request)
    store = get_session_store()
    existing = await store.get(session_id, tenant_id=tenant_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Session not found")
    _ensure_public_session_record_mutable(existing, request=request, action="update")
    session = await store.update(
        session_id,
        tenant_id=tenant_id,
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
    tenant_id = await _authorized_session_tenant(request)
    store = get_session_store()
    existing = await store.get(session_id, tenant_id=tenant_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Session not found")
    _ensure_public_session_record_mutable(existing, request=request, action="delete")
    deleted = await store.delete(session_id, tenant_id=tenant_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    if request.cookies.get(SESSION_COOKIE) == session_id:
        response.delete_cookie(key=SESSION_COOKIE, path="/")
        response.delete_cookie(key=SESSION_COOKIE, path="/api")
    return {"status": "deleted", "session_id": session_id}


@app.post("/api/sessions/{session_id}/expire")
async def expire_session(session_id: str, request: Request):
    tenant_id = await _authorized_session_tenant(request)
    store = get_session_store()
    existing = await store.get(session_id, tenant_id=tenant_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Session not found")
    _ensure_public_session_record_mutable(existing, request=request, action="expire")
    session = await store.expire(session_id, tenant_id=tenant_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return _session_response(session)


@app.post("/api/sessions/expire")
async def expire_due_sessions():
    return {"expired": await get_session_store().expire_due()}


# ═══════════════════════════════════════════════════════════════════════════════
# HEALTH & INFO
# ═══════════════════════════════════════════════════════════════════════════════


async def get_db_pool(request: Request) -> Any:
    """Return a tenant-scoped dashboard database pool for authenticated routes."""
    tenant_id = await _authorized_route_tenant(request, pool=_db_pool)
    return _content_pool_for_tenant(_db_pool, tenant_id)


async def get_optional_db_pool(request: Request) -> Any:
    """Return a tenant-scoped dashboard database pool when available."""
    if _db_pool is None:
        return None
    tenant_id = await _authorized_route_tenant(request, pool=_db_pool)
    return _content_pool_for_tenant(_db_pool, tenant_id)


async def _worker_runtime_payload() -> dict[str, Any]:
    runtime = await asyncio.to_thread(get_docker_runtime_manager().status)
    return dict(runtime.to_dict())


class WorkerControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str | None = None

    @field_validator("role")
    @classmethod
    def _role_allowlisted(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower().replace("-", "_")
        allowed = {"ocr", "embedding", "web_fetch"}
        if normalized not in allowed:
            raise ValueError("role must be one of: embedding, ocr, web_fetch")
        return normalized


@app.get("/v1/admin/workers")
async def v1_admin_workers(request: Request) -> dict[str, Any]:
    await _require_admin_role(request)
    return {"api_version": "v1", "workers_runtime": await _worker_runtime_payload()}


@app.post("/v1/admin/workers/drain")
async def v1_admin_workers_drain(body: WorkerControlRequest, request: Request) -> dict[str, Any]:
    await _require_admin_role(request)
    try:
        runtime = await asyncio.to_thread(get_docker_runtime_manager().drain, body.role)
    except DockerRuntimeOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_docker_runtime_operation_error_detail(exc),
        ) from exc
    return {"api_version": "v1", "workers_runtime": runtime.to_dict()}


@app.post("/v1/admin/workers/resume")
async def v1_admin_workers_resume(body: WorkerControlRequest, request: Request) -> dict[str, Any]:
    await _require_admin_role(request)
    try:
        runtime = await asyncio.to_thread(get_docker_runtime_manager().resume, body.role)
    except DockerRuntimeOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_docker_runtime_operation_error_detail(exc),
        ) from exc
    return {"api_version": "v1", "workers_runtime": runtime.to_dict()}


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
        "database_url": _redact_database_url(config.database_url),
        "image_processing_mode": config.rag_image_ingestion_mode,
        "supported_formats": list(SUPPORTED_UPLOAD_FORMATS),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════


_DANGEROUS_RUNTIME_CONFIG_KEYS = RUNTIME_IMMUTABLE_CONFIG_KEYS

_HIDDEN_RUNTIME_CONFIG_KEYS = frozenset({"rag_changedetection_profiles_secret"})

_ADDITIONAL_LEGACY_CONFIG_FIELDS: dict[str, dict[str, Any]] = {
    "rag_entity_extraction_profile_id": {
        "category": "Entity Extraction",
        "type": "select",
        "nullable": True,
        "options": [],
        "description": "LLM profile used only for entity extraction",
    },
    "rag_graph_promotion_policy": {
        "category": "Graph",
        "type": "select",
        "strict_options": True,
        "options": [
            {"value": "corroborated_v1", "label": "Corroborated evidence"},
            {"value": "manual_single_source_v1", "label": "Single source with human review"},
        ],
    },
    "rag_ollama_base_url": {"category": "Ollama", "type": "string"},
    "rag_ollama_model": {"category": "Ollama", "type": "string"},
    "rag_ollama_embed_model": {"category": "Ollama", "type": "string"},
    "rag_ollama_timeout": {"category": "Ollama", "type": "float", "min": 0.1, "max": 300},
    "rag_embed_model_revision": {"category": "Chunking & Embedding", "type": "string"},
    "rag_runtime_max_latency_ms": {"category": "Runtime Budgets", "type": "integer", "min": 1},
    "rag_runtime_provider_timeout_ms": {
        "category": "Runtime Budgets",
        "type": "integer",
        "min": 1,
        "max": 300000,
    },
    "rag_runtime_max_web_results": {
        "category": "Runtime Budgets",
        "type": "integer",
        "min": 0,
        "max": 100,
    },
    "rag_budget_enforcer_enabled": {"category": "Runtime Budgets", "type": "boolean"},
    "rag_budget_max_tokens_per_session": {
        "category": "Runtime Budgets",
        "type": "integer",
        "min": 1,
    },
    "rag_budget_max_cost_per_session": {
        "category": "Runtime Budgets",
        "type": "float",
        "min": 0,
    },
    "rag_agentic_rag_enabled": {"category": "Agentic", "type": "boolean"},
    "rag_agentic_rag_checkpointing_enabled": {"category": "Agentic", "type": "boolean"},
    "rag_agentic_max_iterations": {"category": "Agentic", "type": "integer", "min": 1, "max": 100},
    "rag_agentic_max_tool_calls": {"category": "Agentic", "type": "integer", "min": 1, "max": 1000},
    "rag_agentic_tool_timeout_seconds": {
        "category": "Agentic",
        "type": "float",
        "min": 0.1,
        "max": 300,
    },
    "rag_workforce_visual_enabled": {"category": "Workforce Visual", "type": "boolean"},
    "rag_workforce_visual_provider": {"category": "Workforce Visual", "type": "string"},
    "rag_workforce_ollama_visual_base_url": {"category": "Workforce Visual", "type": "string"},
    "rag_workforce_ollama_visual_model": {"category": "Workforce Visual", "type": "string"},
    "rag_workforce_ollama_visual_timeout": {
        "category": "Workforce Visual",
        "type": "float",
        "min": 0.1,
        "max": 300,
    },
    "rag_workforce_ollama_visual_response_format": {
        "category": "Workforce Visual",
        "type": "select",
        "options": [
            {"value": "json", "label": "JSON"},
            {"value": "text", "label": "Text"},
        ],
    },
    "rag_web_fetch_enabled": {"category": "Web", "type": "boolean"},
    "rag_web_fetch_timeout_ms": {"category": "Web", "type": "integer", "min": 1, "max": 300000},
    "rag_web_search_enabled": {"category": "Web", "type": "boolean"},
    "rag_web_search_provider": {"category": "Web", "type": "string"},
    "rag_web_search_timeout": {"category": "Web", "type": "float", "min": 0.1, "max": 300},
    "rag_web_search_result_cap": {"category": "Web", "type": "integer", "min": 0, "max": 100},
    "rag_web_search_allowed_hosts": {"category": "Web", "type": "string"},
    "rag_web_search_blocked_hosts": {"category": "Web", "type": "string"},
    "rag_web_search_allow_http": {"category": "Web", "type": "boolean"},
    "rag_graph_write_queue_enabled": {"category": "Graph", "type": "boolean"},
    "rag_loop_enabled": {"category": "Loop", "type": "boolean"},
    "rag_loop_interval_seconds": {"category": "Loop", "type": "float", "min": 1, "max": 86400},
    "rag_answer_timeout": {"category": "Answer", "type": "float", "min": 0.1, "max": 300},
    "rag_answer_streaming_enabled": {"category": "Answer", "type": "boolean"},
}


_TENANT_OWNER_CONFIG_KEYS = frozenset(
    {
        "rag_enabled",
        "rag_lexical_enabled",
        "rag_semantic_enabled",
        "rag_graph_enabled",
        "rag_rerank_enabled",
        "rag_ocr_enabled",
        "rag_ocr_mode",
        "rag_ocr_provider",
        "rag_ocr_model",
        "rag_ocr_backend",
        "rag_image_ingestion_mode",
        "rag_embed_provider",
        "rag_embed_model",
        "rag_rerank_provider",
        "rag_rerank_model",
        "rag_multimodal_embedding_enabled",
        "rag_entity_extraction_enabled",
        "rag_entity_extraction_profile_id",
        "rag_entity_extraction_max_chunks",
        "rag_graph_promotion_policy",
        "rag_graph_backend",
        "rag_graph_store_provider",
        "rag_graph_weight",
        "rag_graph_top_k",
        "rag_entity_types",
        "rag_relation_types",
        "rag_lexical_weight",
        "rag_semantic_weight",
        "rag_top_k",
        "rag_rerank_top_n",
        *(
            key
            for key in RAGConfig.model_fields
            if key.startswith(("rag_ingest_", "rag_ner_", "rag_ontology_", "rag_sql_fallback_"))
            and key != "rag_ingest_max_concurrent_jobs"
        ),
    }
)
for _config_key in _TENANT_OWNER_CONFIG_KEYS:
    if _config_key in RAGConfig.model_fields:
        fallback_meta = {
            "category": "Ingestion" if _config_key.startswith("rag_ingest_") else "Graph"
        }
        _ADDITIONAL_LEGACY_CONFIG_FIELDS[_config_key] = {
            **fallback_meta,
            **_ADDITIONAL_LEGACY_CONFIG_FIELDS.get(_config_key, {}),
        }


def _request_is_installation_admin(request: Request | None) -> bool:
    if request is None:
        return True  # Direct internal compatibility callers have no HTTP authorization surface.
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is not None:
        return bool(getattr(user, "is_admin", False))
    return _header_auth_fallback_enabled(_db_pool) and "admin" in {
        role.strip().lower() for role in request.headers.get("X-Subject-Roles", "").split(",")
    }


def _field_type_name(annotation: object) -> str:
    text = str(annotation)
    if annotation is bool or "bool" in text:
        return "boolean"
    if annotation is int or "int" in text:
        return "integer"
    if annotation is float or "float" in text:
        return "float"
    if "Literal" in text:
        return "select"
    if "list" in text or "tuple" in text:
        return "array"
    return "string"


def _safe_config_field_metadata(key: str, base: dict[str, Any] | None = None) -> dict[str, Any]:
    field = RAGConfig.model_fields.get(key)
    metadata = dict(base or {})
    if field is not None:
        metadata.setdefault("type", _field_type_name(field.annotation))
        if field.description:
            metadata.setdefault("description", field.description)
        metadata["default"] = (
            _redacted(field.default) if _is_secret_config_key(key) else field.default
        )
    metadata.setdefault("category", "Runtime")
    metadata.setdefault("description", key.replace("_", " "))
    return metadata


def _is_mutable_config_key(key: str) -> bool:
    if key in _HIDDEN_RUNTIME_CONFIG_KEYS:
        return False
    if key not in RAGConfig.model_fields:
        return False
    if key in _DANGEROUS_RUNTIME_CONFIG_KEYS or _is_secret_config_key(key):
        return False
    return True


def _is_readable_config_key(key: str) -> bool:
    if key in _HIDDEN_RUNTIME_CONFIG_KEYS:
        return False
    if key in RAGConfig.model_fields:
        return True
    return key in _build_config_metadata()


def _filter_readable_config_metadata(metadata: dict[str, dict]) -> dict[str, dict]:
    filtered: dict[str, dict] = {}
    combined = {**_ADDITIONAL_LEGACY_CONFIG_FIELDS, **metadata}
    for key, meta in combined.items():
        if _is_readable_config_key(key):
            item = _safe_config_field_metadata(key, meta)
            item["mutable"] = _is_mutable_config_key(key)
            if _is_secret_config_key(key):
                item["secret"] = True
            filtered[key] = item
    return filtered


def _filter_mutable_config_metadata(metadata: dict[str, dict]) -> dict[str, dict]:
    filtered: dict[str, dict] = {}
    for key, meta in metadata.items():
        if _is_mutable_config_key(key):
            filtered[key] = _safe_config_field_metadata(key, meta)
    for key in _ADDITIONAL_LEGACY_CONFIG_FIELDS:
        if key not in filtered and _is_mutable_config_key(key):
            extra_meta = _ADDITIONAL_LEGACY_CONFIG_FIELDS[key]
            filtered[key] = _safe_config_field_metadata(key, dict(extra_meta))
    return filtered


def _runtime_config_audit_record_dict(record: Any) -> dict[str, Any] | None:
    if isinstance(record, ConfigAuditLogRecord):
        return {
            "id": record.id,
            "tenant_id": record.tenant_id,
            "config_key": record.config_key,
            "old_value": record.old_value,
            "new_value": _redacted(record.new_value)
            if _is_secret_config_key(record.config_key)
            else record.new_value,
            "actor": record.actor,
            "set_at": _iso_or_none(record.set_at) or "",
            "expires_at": _iso_or_none(record.expires_at),
            "action": "runtime_config_update",
        }
    payload = (
        dict(record)
        if isinstance(record, dict)
        else {
            "id": _row_get(record, "id"),
            "tenant_id": _row_get(record, "tenant_id"),
            "config_key": _row_get(record, "config_key"),
            "old_value": _row_get(record, "old_value"),
            "new_value": _row_get(record, "new_value"),
            "actor": _row_get(record, "actor"),
            "set_at": _row_get(record, "set_at"),
            "expires_at": _row_get(record, "expires_at"),
            "action": _row_get(record, "action"),
        }
    )
    key = str(payload.get("config_key") or "")
    if not key or not _is_mutable_config_key(key):
        return None
    value = payload.get("new_value")
    if isinstance(value, str):
        try:
            payload["new_value"] = json.loads(value)
        except json.JSONDecodeError:
            pass
    payload["id"] = str(payload.get("id") or uuid.uuid4())
    payload["set_at"] = _iso_or_none(payload.get("set_at")) or ""
    payload["expires_at"] = _iso_or_none(payload.get("expires_at"))
    if payload.get("action") is not None:
        payload["action"] = str(payload.get("action"))
    return payload


async def _legacy_config_overrides_for_read(
    pool: DashboardDBPool | None, *, tenant_id: str
) -> dict[str, Any]:
    overrides = await _load_runtime_config_overrides(pool, tenant_id=tenant_id)
    if pool is None:
        overrides.update(await _config_override_store.list_active_overrides(tenant_id))
    return {key: value for key, value in overrides.items() if _is_mutable_config_key(key)}


async def _legacy_config_audit_history_for_read(
    pool: DashboardDBPool | None, *, tenant_id: str
) -> list[dict[str, Any]]:
    records: list[Any] = []
    if pool is not None:
        records.extend(await _get_runtime_config_audit_history(pool, tenant_id=tenant_id))
    else:
        records.extend(await _config_override_store.audit_log(tenant_id))
    return [
        record
        for record in (_runtime_config_audit_record_dict(item) for item in records)
        if record is not None
    ]


def _validate_legacy_config_updates(
    base_config: RAGConfig,
    updates: dict[str, Any],
    metadata: dict[str, dict],
) -> tuple[dict[str, Any], dict[str, str]]:
    errors: dict[str, str] = {}
    accepted: dict[str, Any] = {}
    for key, value in updates.items():
        if key not in metadata:
            errors[key] = "Unknown or immutable configuration field"
            continue
        field_meta = metadata[key]
        if value is None:
            errors[key] = "Value must not be null"
            continue
        field_type = field_meta.get("type")
        if field_type == "select" and field_meta.get("strict_options"):
            if not isinstance(value, str):
                errors[key] = "Value must be a valid option"
                continue
            allowed_values = {
                str(option.get("value"))
                for option in field_meta.get("options", [])
                if isinstance(option, dict) and option.get("value") is not None
            }
            if value not in allowed_values:
                choices = ", ".join(sorted(allowed_values))
                errors[key] = f"Value must be one of: {choices}"
                continue
        if field_type == "boolean" and not isinstance(value, bool):
            errors[key] = "Value must be boolean"
            continue
        if field_type == "integer" and not (isinstance(value, int) and not isinstance(value, bool)):
            errors[key] = "Value must be integer"
            continue
        if field_type == "float" and not (
            isinstance(value, int | float) and not isinstance(value, bool)
        ):
            errors[key] = "Value must be numeric"
            continue
        minimum = field_meta.get("min")
        maximum = field_meta.get("max")
        if isinstance(value, int | float) and not isinstance(value, bool):
            if minimum is not None and float(value) < float(minimum):
                errors[key] = f"Value must be at least {minimum}"
                continue
            if maximum is not None and float(value) > float(maximum):
                errors[key] = f"Value must be at most {maximum}"
                continue
        accepted[key] = value
    if errors:
        return {}, errors
    candidate = base_config.model_dump(mode="python")
    candidate.update(accepted)
    try:
        RAGConfig.model_validate(candidate)
    except ValidationError as exc:
        for error in exc.errors():
            loc = error.get("loc") or ()
            key = str(loc[0]) if loc else "config"
            if key in accepted:
                errors[key] = str(error.get("msg") or "Invalid configuration value")
        for key in accepted:
            errors.setdefault(key, "Invalid configuration value")
    return ({}, errors) if errors else (accepted, {})


def _memory_store_provider_options() -> list[dict[str, str]]:
    """Return configured memory-store choices from the runtime provider registry."""

    from triple_hybrid_rag.providers import (  # noqa: PLC0415
        FACTORY_MEMORY_STORE,
        build_default_provider_registry,
    )

    registry = build_default_provider_registry()
    return [
        {"value": provider_name, "label": provider_name.replace("_", " ").title()}
        for provider_name in registry.allowed_values(FACTORY_MEMORY_STORE)
        if provider_name != "fake"
    ]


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
        "rag_temporal_memory_enabled": {
            "category": "Memory",
            "type": "boolean",
            "description": "Enable tenant memory API operations",
        },
        "rag_memory_store_provider": {
            "category": "Memory",
            "type": "select",
            "description": "Memory store provider",
            "options": _memory_store_provider_options(),
            "strict_options": True,
        },
        "rag_memory_compression_enabled": {
            "category": "Memory",
            "type": "boolean",
            "description": "Enable memory compression",
        },
        "rag_query_cache_enabled": {
            "category": "Retrieval",
            "type": "boolean",
            "description": "Reuse retrieval results while corpus and permissions are unchanged",
        },
        "rag_query_cache_ttl_seconds": {
            "category": "Retrieval",
            "type": "integer",
            "description": "Retrieval cache lifetime in seconds",
            "min": 1,
        },
        # OCR Settings
        "rag_ocr_api_base": {
            "category": "OCR",
            "type": "string",
            "description": "OCR API base URL",
        },
        "rag_ocr_model": {
            "category": "OCR",
            "type": "string",
            "description": "OCR model name",
        },
        "rag_ocr_mode": {
            "category": "OCR",
            "type": "select",
            "description": "OCR ingestion mode",
            "options": [
                {"value": "auto", "label": "Auto"},
                {"value": "qwen", "label": "Qwen"},
                {"value": "deepseek", "label": "DeepSeek"},
                {"value": "off", "label": "Off"},
            ],
        },
        "rag_ocr_backend": {
            "category": "OCR",
            "type": "select",
            "description": "OCR engine for scanned pages",
            "options": [
                {"value": "local_vrag", "label": "Local Visual RAG"},
                {"value": "lighton", "label": "LightOn"},
                {"value": "nemotron", "label": "Nemotron"},
                {"value": "glm", "label": "GLM"},
                {"value": "auto", "label": "Auto"},
            ],
        },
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
            "type": "float",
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
        "rag_semantic_chunking_enabled": {
            "category": "Chunking",
            "type": "boolean",
            "description": "Enable semantic boundary chunking",
        },
        "rag_semantic_chunking_strategy": {
            "category": "Chunking",
            "type": "string",
            "description": "Semantic chunking strategy",
        },
        "rag_semantic_chunking_min_tokens": {
            "category": "Chunking",
            "type": "integer",
            "description": "Minimum semantic chunk tokens",
        },
        "rag_semantic_chunking_max_tokens": {
            "category": "Chunking",
            "type": "integer",
            "description": "Maximum semantic chunk tokens",
        },
        "rag_semantic_chunking_sentence_boundary_required": {
            "category": "Chunking",
            "type": "boolean",
            "description": "Require sentence boundary cuts",
        },
        "rag_semantic_chunking_preserve_code_blocks": {
            "category": "Chunking",
            "type": "boolean",
            "description": "Preserve code blocks during chunking",
        },
        "rag_semantic_chunking_preserve_tables": {
            "category": "Chunking",
            "type": "boolean",
            "description": "Preserve tables during chunking",
        },
        "rag_semantic_chunking_embedding_boundary_enabled": {
            "category": "Chunking",
            "type": "boolean",
            "description": "Use embedding distance boundaries",
        },
        "rag_semantic_chunking_boundary_threshold": {
            "category": "Chunking",
            "type": "float",
            "description": "Semantic boundary threshold",
            "min": 0.0,
            "max": 1.0,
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
        "jina_api_key": {
            "category": "Provider Secrets",
            "type": "password",
            "description": "Jina API key",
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
        "rag_ontology_review_enabled": {
            "category": "Graph",
            "type": "boolean",
            "description": "Enable ontology review workflow",
        },
        "rag_ontology_allowed_entity_types": {
            "category": "Graph",
            "type": "array",
            "description": "Allowed ontology entity labels",
        },
        "rag_ontology_allowed_relation_types": {
            "category": "Graph",
            "type": "array",
            "description": "Allowed ontology relation labels",
        },
        "rag_ontology_suggestion_confidence_threshold": {
            "category": "Graph",
            "type": "float",
            "description": "Ontology suggestion confidence threshold",
        },
        "rag_ontology_unknown_label_policy": {
            "category": "Graph",
            "type": "string",
            "description": "Policy for unknown ontology labels",
        },
        # Analytics
        "rag_brier_calibration_enabled": {
            "category": "Analytics",
            "type": "boolean",
            "description": "Enable tenant-scoped Brier calibration analytics",
        },
        "rag_evidence_chain_confidence_enabled": {
            "category": "Analytics",
            "type": "boolean",
            "description": "Enable tenant-scoped evidence-chain confidence analytics",
        },
        # Observability
        "rag_metrics_enabled": {
            "category": "Observability",
            "type": "boolean",
            "description": "Enable the global Prometheus /metrics route at dashboard startup",
        },
        "log_level": {"category": "Observability", "type": "string", "description": "Log level"},
    }
    return metadata


async def get_config_metadata(
    request: Request, db_pool: Any, *, mutable_only: bool = True
) -> dict[str, dict]:
    """Get configuration parameter metadata, enriching provider fields with active profiles."""
    tenant_id = (
        await _authorized_route_tenant(request, pool=db_pool) if request is not None else "default"
    )
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    metadata = (
        _filter_mutable_config_metadata(_build_config_metadata())
        if mutable_only
        else _filter_readable_config_metadata(_build_config_metadata())
    )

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
                    tenant_id,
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
                # Factory selector values remain factory names. A profile UUID is
                # a different contract and belongs only in explicit binding fields.
                metadata["rag_entity_extraction_profile_id"]["options"] = kind_map.get("llm", [])
        except Exception:
            pass  # Degraded mode — no dropdown options

    if request is not None and not _request_is_installation_admin(request):
        user = getattr(getattr(request, "state", None), "auth_user", None)
        roles = {str(role).lower() for role in getattr(user, "roles", [])}
        if user is None and _header_auth_fallback_enabled(db_pool):
            roles = {
                role.strip().lower()
                for role in request.headers.get("X-Subject-Roles", "").split(",")
            }
        owner = bool(roles & {"owner", "admin"})
        for key, meta in metadata.items():
            meta["mutable"] = (
                owner and key in _TENANT_OWNER_CONFIG_KEYS and _is_mutable_config_key(key)
            )
        if mutable_only:
            metadata = {key: meta for key, meta in metadata.items() if meta.get("mutable")}
    return metadata


@app.get("/api/config")
async def get_config(
    request: Request = None,  # type: ignore[assignment]
    db_pool: Annotated[DashboardDBPool | None, Depends(get_optional_db_pool)] = None,
):
    """Get current configuration with metadata."""
    tenant_id = (
        await _authorized_route_tenant(request, pool=db_pool) if request is not None else "default"
    )
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    db_overrides = await _legacy_config_overrides_for_read(db_pool, tenant_id=tenant_id)
    config = await _effective_tenant_config(db_pool, tenant_id)
    metadata = await get_config_metadata(request, db_pool, mutable_only=False)

    # Build response with values and metadata
    result = {}
    for key, meta in metadata.items():
        value = db_overrides.get(key, getattr(config, key, None))
        if _is_secret_config_key(key):
            value = _redacted(value)
        result[key] = {
            "value": value,
            "source": "tenant_override" if key in db_overrides else "installation",
            **meta,
        }
    if config.rag_entity_extraction_profile_id is not None:
        from triple_hybrid_rag.extraction_profiles import load_extraction_profile

        profile = await load_extraction_profile(
            db_pool, tenant_id, config.rag_entity_extraction_profile_id
        )
        if "rag_ner_model" in result:
            result["rag_ner_model"].update(
                value=profile["model"], source="extraction_profile", mutable=False
            )

    # Get unique categories
    categories = sorted({m["category"] for m in metadata.values()})

    audit_history = await _legacy_config_audit_history_for_read(db_pool, tenant_id=tenant_id)

    return {"config": result, "categories": categories, "audit_history": audit_history}


@app.post("/api/config")
async def update_config(
    update: ConfigUpdate,
    request: Request = None,  # type: ignore[assignment]
    pool: Annotated[DashboardDBPool | None, Depends(get_optional_db_pool)] = None,
):
    if not isinstance(update.updates, dict):
        raise HTTPException(status_code=422, detail={"reason": "updates_must_be_object"})

    tenant_id = await _authorized_route_tenant(request, pool=pool)
    if request is not None:
        await _require_admin_or_owner_role(request, pool=pool)
    scoped_pool = _content_pool_for_tenant(pool, tenant_id) if hasattr(pool, "acquire") else pool
    actor = (
        _subject_from_request(request, fallback="dashboard-admin")
        if request is not None
        else "dashboard-admin"
    )
    metadata = await get_config_metadata(request, scoped_pool)
    effective_config = await _effective_tenant_config(pool, tenant_id)

    rejected: list[str] = []
    errors: dict[str, str] = {}
    candidate_updates: dict[str, Any] = {}
    for key, value in update.updates.items():
        if _is_secret_config_key(key):
            rejected.append(key)
            errors[key] = (
                "Secret-like runtime overrides are rejected; configure provider profile secrets instead"
            )
            continue
        candidate_updates[key] = value

    accepted, validation_errors = _validate_legacy_config_updates(
        effective_config, candidate_updates, metadata
    )
    installation_config = get_settings()
    for key in (
        "rag_ingest_max_file_bytes",
        "rag_ingest_max_batch_files",
        "rag_ingest_max_batch_bytes",
        "rag_ingest_upload_concurrency",
        "rag_ingest_max_pages",
        "rag_ingest_max_image_pixels",
        "rag_ingest_image_max_edge",
        "rag_ingest_max_image_bytes",
    ):
        if key in accepted and accepted[key] > getattr(installation_config, key):
            validation_errors[key] = "Value exceeds the installation limit"
    if validation_errors:
        raise HTTPException(
            status_code=422,
            detail={
                "reason": "invalid_config_updates",
                "errors": validation_errors,
                "rejected_keys": rejected,
            },
        )

    candidate_config = RAGConfig.model_validate({**effective_config.model_dump(), **accepted})
    extraction_update = any(
        key.startswith(("rag_ner_", "rag_ontology_", "rag_entity_extraction_"))
        or key in {"rag_entity_types", "rag_relation_types"}
        for key in accepted
    )
    binding = candidate_config.rag_entity_extraction_profile_id
    if extraction_update and binding is not None:
        from triple_hybrid_rag.extraction_profiles import (
            ExtractionProfileError,
            extraction_profile_fingerprint,
            load_extraction_profile,
        )

        try:
            profile = await load_extraction_profile(scoped_pool, tenant_id, binding)
            if candidate_config.rag_entity_extraction_enabled:
                proof = _json_value(profile.get("readiness_payload") or {}).get(
                    "entity_extraction", {}
                )
                if proof.get("status") != "ready" or proof.get(
                    "fingerprint"
                ) != extraction_profile_fingerprint(profile, candidate_config):
                    raise ExtractionProfileError("extraction_readiness_required")
            if "rag_ner_model" in accepted:
                raise ExtractionProfileError("extraction_model_is_controlled_by_profile")
        except ExtractionProfileError as exc:
            raise HTTPException(422, detail={"reason": exc.reason}) from exc
    elif extraction_update and accepted.get("rag_entity_extraction_enabled") is True:
        raise HTTPException(422, detail={"reason": "extraction_profile_required"})

    persistence = {
        "mode": ConfigOverrideStore.persistence_mode,
        "persisted": False,
        "reason": "no_mutable_updates",
        "env_mutated": False,
        "message": "No mutable runtime overrides were accepted; .env and database were not modified",
    }
    should_reset_runtime = False
    async with _runtime_config_lock:
        if accepted:
            if scoped_pool is None or not hasattr(scoped_pool, "acquire"):
                raise HTTPException(
                    status_code=503,
                    detail={"reason": "config_persistence_unavailable"},
                )
            persisted = await _persist_runtime_config_overrides(
                scoped_pool,
                tenant_id=tenant_id,
                overrides=accepted,
                actor=actor,
            )
            persisted_payload = persisted if isinstance(persisted, dict) else {}
            if persisted_payload.get("persisted") and persisted_payload.get("applied", True):
                persistence = {
                    "mode": "postgres_runtime_overrides",
                    "persisted": True,
                    "env_mutated": False,
                    "message": "Runtime overrides applied in memory; .env was not modified",
                }
                should_reset_runtime = True
            else:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "reason": "config_persistence_unavailable",
                        "persistence": persisted_payload,
                    },
                )
    if should_reset_runtime:
        reset_embedder()
    return {
        "status": "updated",
        "updated_keys": list(accepted.keys()),
        "rejected_keys": rejected,
        "errors": errors,
        "persistence": persistence,
    }


@app.post("/api/config/reset")
async def reset_config_overrides(
    reset: ConfigResetRequest,
    request: Request,
    pool: Annotated[DashboardDBPool | None, Depends(get_optional_db_pool)],
):
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    await _require_admin_or_owner_role(request, pool=pool)
    scoped_pool = _content_pool_for_tenant(pool, tenant_id)
    actor = _subject_from_request(request, fallback="dashboard-admin")
    metadata = await get_config_metadata(request, scoped_pool)
    accepted: list[str] = []
    rejected: list[str] = []
    errors: dict[str, str] = {}
    for key in reset.keys:
        if _is_secret_config_key(key):
            rejected.append(key)
            errors[key] = "Secret-like runtime overrides are rejected"
        elif key not in metadata or not metadata[key].get("mutable", True):
            errors[key] = "Unknown or immutable configuration field"
        else:
            accepted.append(key)
    if any(key not in rejected for key in errors):
        raise HTTPException(
            status_code=422,
            detail={"reason": "invalid_config_reset", "errors": errors, "rejected_keys": rejected},
        )

    overrides = await _legacy_config_overrides_for_read(scoped_pool, tenant_id=tenant_id)
    after_reset = RAGConfig.model_validate(
        {
            **get_settings().model_dump(),
            **{key: value for key, value in overrides.items() if key not in accepted},
        }
    )
    extraction_reset = any(
        key.startswith(("rag_ner_", "rag_ontology_", "rag_entity_extraction_"))
        or key in {"rag_entity_types", "rag_relation_types"}
        for key in accepted
    )
    if extraction_reset and after_reset.rag_entity_extraction_enabled:
        from triple_hybrid_rag.extraction_profiles import (
            ExtractionProfileError,
            extraction_profile_fingerprint,
            load_extraction_profile,
        )

        if after_reset.rag_entity_extraction_profile_id is None:
            raise HTTPException(422, detail={"reason": "extraction_profile_required"})
        try:
            profile = await load_extraction_profile(
                scoped_pool, tenant_id, after_reset.rag_entity_extraction_profile_id
            )
            proof = _json_value(profile.get("readiness_payload") or {}).get("entity_extraction", {})
            if proof.get("status") != "ready" or proof.get(
                "fingerprint"
            ) != extraction_profile_fingerprint(profile, after_reset):
                raise ExtractionProfileError("extraction_readiness_required")
        except ExtractionProfileError as exc:
            raise HTTPException(422, detail={"reason": exc.reason}) from exc

    async with _runtime_config_lock:
        if accepted and (scoped_pool is None or not hasattr(scoped_pool, "acquire")):
            raise HTTPException(
                status_code=503,
                detail={"reason": "config_persistence_unavailable"},
            )
        persistence = await _clear_runtime_config_overrides(
            scoped_pool,
            tenant_id=tenant_id,
            config_keys=accepted,
            actor=actor,
        )
        if accepted and not (
            isinstance(persistence, dict)
            and persistence.get("persisted")
            and persistence.get("applied")
        ):
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "config_persistence_unavailable",
                    "persistence": persistence if isinstance(persistence, dict) else {},
                },
            )
    if accepted:
        reset_embedder()
    return {
        "status": "reset",
        "reset_keys": accepted,
        "rejected_keys": rejected,
        "errors": {key: errors[key] for key in rejected if key in errors},
        "persistence": persistence,
    }


@app.post("/api/config/reload")
async def reload_config(request: Request):
    """Reload base configuration after admin authorization without changing overrides."""
    await _require_admin_role(request)
    reset_settings()
    return {"status": "reloaded", "env_mutated": False}


# ═══════════════════════════════════════════════════════════════════════════════
# TENANT MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/api/tenants")
async def list_tenants(user: AuthSession = Depends(get_current_user)):  # noqa: B008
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
    user: AuthSession = Depends(get_current_user),  # noqa: B008
):
    """Create a new tenant and auto-add the creator as owner."""
    pool = await _require_identity_mutation_pool()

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
    user: AuthSession = Depends(get_current_user),  # noqa: B008
):
    """Delete a tenant (only its owner can). Cascade removes memberships."""
    pool = await _require_identity_mutation_pool()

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
    user: AuthSession = Depends(get_current_user),  # noqa: B008
):
    """List all members of a tenant (accessible to any member)."""
    pool = await _resolve_db_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable") from None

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
    user: AuthSession = Depends(get_current_user),  # noqa: B008
):
    """Invite a user to a tenant by email (only the owner can invite)."""
    pool = await _require_identity_mutation_pool()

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
    user: AuthSession = Depends(get_current_user),  # noqa: B008
):
    """Remove a member from a tenant (only the owner can remove)."""
    pool = await _require_identity_mutation_pool()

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
    user: AuthSession = Depends(require_admin),  # noqa: B008
) -> list[UserPublic]:
    """List all users (admin only).  Never exposes password_hash."""
    pool = await _resolve_db_pool()
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable") from None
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
    user: AuthSession = Depends(require_admin),  # noqa: B008
) -> UserPublic:
    """Create a new user (admin only).  Password is validated and hashed."""
    pool = await _require_identity_mutation_pool()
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
    user: AuthSession = Depends(require_admin),  # noqa: B008
) -> UserPublic:
    """Promote a user to admin."""
    pool = await _require_identity_mutation_pool()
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
    user: AuthSession = Depends(require_admin),  # noqa: B008
) -> UserPublic:
    """Demote a user from admin (blocks if last admin)."""
    pool = await _require_identity_mutation_pool()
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


@app.post("/api/admin/users/{user_id}/reset-password")
async def admin_reset_user_password(
    user_id: str,
    body: ResetUserPasswordRequest,
    user: AuthSession = Depends(require_admin),  # noqa: B008
) -> dict[str, str]:
    """Reset a user's password without exposing the password hash."""
    pool = await _require_identity_mutation_pool()
    svc = UserService(pool)
    existing = await svc.get_user_by_id(user_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")
    try:
        await svc.change_password(user_id, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"detail": "Password reset", "user_id": user_id}


@app.delete("/api/admin/users/{user_id}")
async def admin_delete_user(
    user_id: str,
    user: AuthSession = Depends(require_admin),  # noqa: B008
) -> dict[str, str]:
    """Delete a user (admin only).  ON DELETE CASCADE removes memberships."""
    pool = await _require_identity_mutation_pool()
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
DOCUMENT_STORAGE_DIR = Path(
    _bootstrap.dashboard_environment_value("THR_DASHBOARD_DOCUMENT_STORAGE_DIR")
    or str(PROJECT_ROOT / "storage" / "documents")
)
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


def _canonical_ingestion_service_kwargs(
    service_cls: Any,
    *,
    config: Any,
    tenant_id: str,
    collection: str,
    pool: Any | None,
    job_store: Any | None = None,
) -> dict[str, Any]:
    kwargs = {
        "config": config,
        "tenant_id": tenant_id,
        "collection": collection,
        "pool": pool,
    }
    if job_store is not None:
        kwargs["job_store"] = job_store
    try:
        signature = inspect.signature(service_cls)
    except (TypeError, ValueError):
        return kwargs
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in signature.parameters}


async def _canonical_ingestion_persistence_failure(
    pool: Any | None,
    *,
    tenant_id: str,
    metadata: dict[str, Any],
    stats: Any | None,
) -> str | None:
    if pool is None or _is_dashboard_test_pool(pool):
        return None
    document_id = metadata.get("document_id") or metadata.get("id")
    if not document_id:
        return "missing_persisted_document_id"
    try:
        document_uuid = uuid.UUID(str(document_id))
    except (TypeError, ValueError):
        return "invalid_persisted_document_id"
    try:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT
                    EXISTS(
                        SELECT 1 FROM rag_documents
                        WHERE tenant_id = $1 AND id = $2::uuid
                    ) AS has_document,
                    (
                        SELECT COUNT(*) FROM rag_parent_chunks
                        WHERE tenant_id = $1 AND document_id = $2::uuid
                    ) AS parent_chunks,
                    (
                        SELECT COUNT(*) FROM rag_retrieval_occurrences
                        WHERE tenant_id = $1 AND document_id = $2::uuid
                    ) AS child_chunks
                """,
                tenant_id,
                document_uuid,
            )
    except Exception as exc:
        return f"persistence_check_failed:{type(exc).__name__}"
    if row is None or not bool(_row_get(row, "has_document", False)):
        return "document_not_persisted"
    expected_parents = int(getattr(stats, "parent_chunks", 0) or 0) if stats is not None else 0
    expected_children = int(getattr(stats, "child_chunks", 0) or 0) if stats is not None else 0
    stored_parents = int(_row_get(row, "parent_chunks", 0) or 0)
    stored_children = int(_row_get(row, "child_chunks", 0) or 0)
    if expected_parents > 0 and stored_parents <= 0:
        return "parent_chunks_not_persisted"
    if expected_children > 0 and stored_children <= 0:
        return "child_chunks_not_persisted"
    return None


async def run_ingestion(
    job_id: str,
    file_path: Path,
    tenant_id: str = DEFAULT_TENANT_ID,
    *,
    source_uri: str | None = None,
    parent_lease_owner: str | None = None,
) -> None:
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
    if job.tenant_id != tenant_id:
        return
    raw_pool = None
    try:
        raw_pool = await _resolve_db_pool()
        base_config = await _effective_tenant_config(raw_pool, tenant_id, provider_kinds=())
        config = await _effective_tenant_config(
            raw_pool,
            tenant_id,
            provider_kinds=_ingestion_provider_profile_kinds(base_config),
        )
        scoped_pool = _content_pool_for_tenant(raw_pool, tenant_id)
        snapshot = job.accepted_metadata.get("config_snapshot")
        if snapshot:
            from triple_hybrid_rag.ingestion.config_snapshot import restore_ingestion_config

            config = restore_ingestion_config(config, snapshot)
        else:
            config, snapshot = await _capture_ingestion_config(
                scoped_pool or raw_pool, tenant_id, config
            )
            job.accepted_metadata = (
                ingestion_runtime.dashboard_ingestion_freeze_legacy_config_snapshot(
                    job.accepted_metadata,
                    snapshot,
                    frozen_at=datetime.now(UTC).isoformat(),
                    origin="legacy_resume",
                )
            )
            job.error = None
            job.updated_at = datetime.utcnow().isoformat()
            await _persist_dashboard_ingestion_job_update(
                tenant_id, job, expected_lease_owner=parent_lease_owner
            )
    except Exception as exc:
        job.status = "failed"
        job.error = str(exc)
        job.updated_at = datetime.utcnow().isoformat()
        await _persist_dashboard_ingestion_job_update(
            tenant_id, job, expected_lease_owner=parent_lease_owner
        )
        return
    if hasattr(ingestion_service, "CanonicalIngestionService"):
        service_cls = ingestion_service.CanonicalIngestionService
        collection = str(job.accepted_metadata.get("collection") or "general")
        if (
            scoped_pool is None
            and str(getattr(service_cls, "__module__", "")).startswith("triple_hybrid_rag.")
            and not _header_auth_fallback_enabled(raw_pool)
        ):
            job.status = "failed"
            job.error = "Database unavailable for canonical ingestion"
            job.updated_at = datetime.utcnow().isoformat()
            await _persist_dashboard_ingestion_job_update(
                tenant_id, job, expected_lease_owner=parent_lease_owner
            )
            return
        canonical_job_id = _dashboard_ingestion_canonical_job_id(job_id)
        job.result = dict(job.result or {})
        job.result.setdefault("canonical_job_id", canonical_job_id)
        job.result.setdefault("canonical_child_job_id", canonical_job_id)
        job.result.setdefault("durable_file_path", str(file_path))
        job.result.setdefault("canonical_source_uri", source_uri or str(file_path))
        job_store = None
        if scoped_pool is not None and str(getattr(service_cls, "__module__", "")).startswith(
            "triple_hybrid_rag."
        ):
            job_store = ingestion_service.WorkflowBackedIngestionJobStore(
                _dashboard_ingestion_workflow_store(scoped_pool)
            )
        try:
            service = service_cls(
                **_canonical_ingestion_service_kwargs(
                    service_cls,
                    config=config,
                    tenant_id=tenant_id,
                    collection=collection,
                    pool=scoped_pool,
                    job_store=job_store,
                )
            )
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.updated_at = datetime.utcnow().isoformat()
            await _persist_dashboard_ingestion_job_update(
                tenant_id, job, expected_lease_owner=parent_lease_owner
            )
            return
        try:

            async def _progress(state: Any) -> None:
                snapshot = ingestion_runtime.dashboard_ingestion_canonical_state_snapshot(state)
                # Only the final persistence check below may publish completion.
                job.status = "processing"
                job.current_stage = snapshot.get("current_stage")
                job.stages = [
                    IngestionStage(
                        name=stage["stage"],
                        status=stage["status"],
                        items_processed=int(stage.get("counters", {}).get("completed", 0)),
                        error=stage.get("error"),
                        details={
                            "counters": stage.get("counters", {}),
                            "attempt": stage.get("attempt"),
                        },
                    )
                    for stage in snapshot.get("stages", [])
                ]
                job.counters = {
                    stage["stage"]: stage.get("counters", {})
                    for stage in snapshot.get("stages", [])
                }
                for field in (
                    "content_status",
                    "extraction_status",
                    "graph_status",
                    "entity_extraction_status",
                    "entity_extraction_result",
                    "entity_extraction_error",
                ):
                    value = snapshot.get(field)
                    if value is not None:
                        setattr(job, field, value)
                job.updated_at = datetime.now(UTC).isoformat()
                await _persist_dashboard_ingestion_job_update(
                    tenant_id, job, expected_lease_owner=parent_lease_owner
                )

            request_source_uri = (
                source_uri
                or await ingestion_runtime.dashboard_ingestion_source_uri(
                    job, file_path, job_store.workflow_store if job_store is not None else None
                )
            )
            request = ingestion_service.IngestionServiceRequest(
                file_path=file_path,
                tenant_id=tenant_id,
                collection=collection,
                job_id=canonical_job_id,
                source_uri=request_source_uri,
                source_metadata={
                    key: value
                    for key, value in job.accepted_metadata.items()
                    if key
                    in {
                        "batch_id",
                        "client_file_id",
                        "relative_path",
                        "file_sha256",
                        "original_filename",
                    }
                },
            )
            job.status = "running"
            job.attempt += 1
            job.error = None
            job.updated_at = datetime.utcnow().isoformat()
            await _persist_dashboard_ingestion_job_update(
                tenant_id, job, expected_lease_owner=parent_lease_owner
            )
            if job.accepted_metadata.get("operation") == "entity_extraction":
                job.current_stage = "entity_extraction"
                job.stages = [IngestionStage(name="entity_extraction", status="running")]
                await _persist_dashboard_ingestion_job_update(
                    tenant_id, job, expected_lease_owner=parent_lease_owner
                )
                outcome = await service.repair_entity_extraction(
                    tenant_id=tenant_id,
                    document_id=job.accepted_metadata["document_id"],
                    chunk_ids=job.accepted_metadata.get("chunk_ids"),
                )
                job.entity_extraction_status = job.extraction_status = outcome["status"]
                job.entity_extraction_result = outcome.get("result") or {}
                job.entity_extraction_error = job.error = outcome.get("error")
                job.status = "failed" if outcome["status"] == "failed" else "completed"
                job.stages[0].status = job.status
                job.stages[0].error = job.error
                job.content_status = "ready"
                graph_pending_count = int(
                    job.entity_extraction_result.get("candidate_facts_pending", 0) or 0
                )
                graph_published_count = int(
                    job.entity_extraction_result.get("published_relations", 0) or 0
                )
                graph_reviewed_count = int(
                    job.entity_extraction_result.get("candidate_facts_reviewed", 0) or 0
                )
                graph_total_count = int(
                    job.entity_extraction_result.get(
                        "candidate_facts_total",
                        job.entity_extraction_result.get("candidate_facts", 0),
                    )
                    or 0
                )
                if job.status == "failed":
                    job.graph_status = "failed"
                elif graph_pending_count > 0:
                    job.graph_status = "awaiting_review"
                elif graph_published_count > 0:
                    job.graph_status = "published"
                elif graph_reviewed_count > 0 or graph_total_count > 0:
                    job.graph_status = "reviewed"
                else:
                    job.graph_status = "empty"
                job.result = {
                    "document_id": job.accepted_metadata["document_id"],
                    **outcome,
                    "content_status": job.content_status,
                    "graph_status": job.graph_status,
                }
                job.terminal_result = dict(job.result)
                job.progress = 1.0 if job.status == "completed" else 0.0
                job.completed_at = datetime.now(UTC).isoformat()
                job.updated_at = job.completed_at
                return
            result = await service.ingest_file(request, progress_callback=_progress)
            prior_result = dict(job.result or {})
            metadata = dict(getattr(result, "metadata", {}) or {})
            metadata.setdefault("canonical_job_id", canonical_job_id)
            metadata.setdefault("canonical_child_job_id", canonical_job_id)
            metadata.setdefault(
                "durable_file_path", prior_result.get("durable_file_path", str(file_path))
            )
            metadata.setdefault("canonical_source_uri", request_source_uri)
            stats = getattr(result, "stats", None)
            persistence_failure = None
            if getattr(result, "success", False):
                persistence_failure = await _canonical_ingestion_persistence_failure(
                    scoped_pool, tenant_id=tenant_id, metadata=metadata, stats=stats
                )
            job.status = (
                "completed"
                if getattr(result, "success", False) and persistence_failure is None
                else "failed"
            )
            job.result = metadata
            job.terminal_result = dict(metadata)
            for field in (
                "content_status",
                "extraction_status",
                "graph_status",
                "entity_extraction_status",
                "entity_extraction_result",
                "entity_extraction_error",
            ):
                if metadata.get(field) is not None:
                    setattr(job, field, metadata[field])
            if persistence_failure is not None:
                job.error = persistence_failure
                job.result["persistence_check"] = {
                    "status": "failed",
                    "reason": persistence_failure,
                }
            elif getattr(result, "error", None):
                job.error = str(result.error)
            else:
                job.error = None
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
            job.completed_at = datetime.now(UTC).isoformat()
            job.terminal_result = dict(job.result)
            job.updated_at = datetime.utcnow().isoformat()
            return
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.completed_at = datetime.now(UTC).isoformat()
            job.updated_at = datetime.utcnow().isoformat()
        finally:
            try:
                await service.close()
            finally:
                await _persist_dashboard_ingestion_job_update(
                    tenant_id, job, expected_lease_owner=parent_lease_owner
                )
        return

    # Legacy fallback stages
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

        # ═══════════════════════════════════════════════════════════════════
        # Stage 1: Document Loading
        # ═══════════════════════════════════════════════════════════════════
        stages[0].status = "running"
        stages[0].messages.append(f"Loading file: {file_path.name}")
        job.progress = 0.05
        job.updated_at = datetime.utcnow().isoformat()

        loader = DocumentLoader(
            pdf_dpi=300,
            extract_tables=True,
        )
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
        image_processing_mode = str(config.rag_image_ingestion_mode or "auto").lower()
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
                        ocr_page_result = await ocr_processor.process_image(page.image_data)
                        if ocr_page_result.text and not ocr_page_result.error:
                            ocr_texts[page_idx] = ocr_page_result.text
                            stages[1].messages.append(
                                f"  • OCR page {page_idx + 1}: {len(ocr_page_result.text)} chars"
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
                        ocr_page_result = await ocr_processor.process_image(page.image_data)
                        if ocr_page_result.text and not ocr_page_result.error:
                            ocr_texts[page_idx] = ocr_page_result.text
                            stages[1].messages.append(
                                f"  • OCR page {page_idx + 1}: {len(ocr_page_result.text)} chars"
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

        parent_chunks: list[ParentChunk] = []
        child_chunks: list[ChildChunk] = []

        if has_text:
            stages[2].messages.append("→ Creating text chunks (hierarchical)...")
            chunker = HierarchicalChunker(config=config)
            parent_chunks, child_chunks = chunker.split_document(
                text=full_text,
                document_id=document_id,
                tenant_id=tenant_id,
            )
            stages[2].messages.append(f"  • {len(parent_chunks)} parent chunks")
            stages[2].messages.append(f"  • {len(child_chunks)} child chunks")

        # Create multimodal chunks for pages with BOTH OCR text AND image
        # These will use combined text+image embedding
        multimodal_chunks: list[ChildChunk] = []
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
                    tenant_id=tenant_id,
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
                    tenant_id=tenant_id,
                    index_in_parent=0,
                    text=ocr_text,  # Full OCR text
                    token_count=len(ocr_text.split()),
                    page=page_num,
                    modality=Modality.IMAGE,  # Mark as multimodal
                )
                mm_chunk.image_data = img_data
                cast(Any, mm_chunk).ocr_text = ocr_text  # Store OCR text for combined embedding
                multimodal_chunks.append(mm_chunk)

            stages[2].messages.append(f"  • {len(multimodal_chunks)} multimodal chunks created")

        # Create image-only chunks (no OCR text available)
        image_only_chunks: list[ChildChunk] = []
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
                    tenant_id=tenant_id,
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
                    tenant_id=tenant_id,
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

        pool = _content_pool_for_tenant(_db_pool, tenant_id)
        if pool is None:
            raise RuntimeError("Database unavailable")
        stages[4].messages.append("✓ Database connection established")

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
                tenant_id,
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
                    tenant_id,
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
                embedding_values = chunk.embedding
                embedding_str = _vector_literal(embedding_values) if embedding_values else None

                # Handle image embedding
                image_embedding_values = chunk.image_embedding
                image_embedding_str = (
                    _vector_literal(image_embedding_values) if image_embedding_values else None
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
                    tenant_id,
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

        job.progress = 0.85
        job.updated_at = datetime.utcnow().isoformat()

        # ═══════════════════════════════════════════════════════════════════
        # Stage 6: Entity Extraction (Optional)
        # ═══════════════════════════════════════════════════════════════════
        entities_count = 0
        relations_count = 0
        relations_extracted_count = 0
        candidate_facts_count = 0
        candidate_facts_total = 0
        published_relations_count = 0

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
                relations_extracted_count = len(extraction.relations)

                stages[5].messages.append(
                    f"Extracted {len(extraction.entities)} entities, {relations_extracted_count} relations"
                )

                # CRITICAL: Store entities in database for PuppyGraph
                if not extraction.is_empty:
                    stages[5].messages.append("Storing graph data in PostgreSQL...")
                    entity_store = GraphEntityStore(config=config)
                    try:
                        store_result = await entity_store.store(
                            result=extraction,
                            chunks=chunks_to_process,
                            tenant_id=tenant_id,
                            document_id=doc_id,
                        )
                        entities_count = store_result["entities"]
                        relations_count = store_result["relations"]
                        mentions_count = store_result["mentions"]
                        candidate_facts_count = store_result.get("candidate_facts", relations_count)
                        candidate_facts_total = store_result.get(
                            "candidate_facts_total", candidate_facts_count
                        )
                        published_relations_count = store_result.get("published_relations", 0)
                        stages[5].messages.append(
                            "✓ Stored: "
                            f"{entities_count} entities, {mentions_count} mentions, "
                            f"{candidate_facts_count} new relation candidates"
                        )
                        stages[5].details["entities"] = entities_count
                        stages[5].details["mentions"] = mentions_count
                        stages[5].details["relations"] = relations_count
                        stages[5].details["relations_extracted"] = relations_extracted_count
                        stages[5].details["candidate_facts"] = candidate_facts_count
                        stages[5].details["candidate_facts_total"] = candidate_facts_total
                        stages[5].details["published_relations"] = published_relations_count
                    finally:
                        await entity_store.close()
                else:
                    entities_count = 0
                    relations_count = 0
                    relations_extracted_count = 0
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
            "relations_extracted": relations_extracted_count,
            "candidate_facts": candidate_facts_count,
            "candidate_facts_total": candidate_facts_total,
            "published_relations": published_relations_count,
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

    await _persist_dashboard_ingestion_job_update(
        tenant_id, job, expected_lease_owner=parent_lease_owner
    )


async def _capture_ingestion_config(
    pool: Any, tenant_id: str, effective_config: RAGConfig
) -> tuple[RAGConfig, dict[str, Any]]:
    if effective_config.rag_entity_extraction_enabled:
        from triple_hybrid_rag.extraction_profiles import (
            ExtractionProfileError,
            extraction_profile_fingerprint,
            load_extraction_profile,
        )

        binding = effective_config.rag_entity_extraction_profile_id
        if binding is None:
            raise HTTPException(409, detail={"reason": "extraction_profile_required"})
        try:
            profile = await load_extraction_profile(pool, tenant_id, binding)
            fingerprint = extraction_profile_fingerprint(profile, effective_config)
            proof = _json_value(profile.get("readiness_payload") or {}).get("entity_extraction", {})
            if proof.get("status") != "ready" or proof.get("fingerprint") != fingerprint:
                raise ExtractionProfileError("extraction_readiness_required")
            effective_config = effective_config.model_copy(
                update={"rag_entity_extraction_expected_fingerprint": fingerprint}
            )
        except ExtractionProfileError as exc:
            raise HTTPException(409, detail={"reason": exc.reason}) from exc
    from triple_hybrid_rag.ingestion.config_snapshot import ingestion_config_snapshot

    return effective_config, ingestion_config_snapshot(effective_config)


class IngestionBatchFileRequest(BaseModel):
    client_file_id: str = Field(min_length=1, max_length=2048)
    relative_path: str = Field(min_length=1, max_length=4096)
    name: str = Field(min_length=1, max_length=255)
    size: int = Field(ge=0)


class IngestionBatchRequest(BaseModel):
    batch_id: str | None = None
    collection: str = "general"
    files: list[IngestionBatchFileRequest] = Field(min_length=1, max_length=10000)


def _require_batch_client_file_pair(batch_id: str | None, client_file_id: str | None) -> None:
    """Validate the batch/direct upload contract for ``/api/ingest/upload``.

    ``client_file_id`` alone is the supported direct-upload contract: the
    dashboard sends it for every file and only attaches ``batch_id`` when it
    created a manifest. A batch id without a client file id is the only
    half-specified combination.
    """

    if batch_id and not client_file_id:
        raise HTTPException(422, detail={"reason": "batch_id_requires_client_file_id"})


@app.get("/api/ingest/capabilities")
async def ingestion_capabilities(request: Request):
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    config = await _effective_tenant_config(pool, tenant_id)
    return {
        "tenant_id": tenant_id,
        "supported_formats": SUPPORTED_UPLOAD_FORMATS,
        "limits": {
            "max_file_bytes": config.rag_ingest_max_file_bytes,
            "max_request_bytes": MAX_UPLOAD_REQUEST_BODY_BYTES,
            "max_batch_files": config.rag_ingest_max_batch_files,
            "max_batch_bytes": config.rag_ingest_max_batch_bytes,
            "upload_concurrency": config.rag_ingest_upload_concurrency,
            "max_pages": config.rag_ingest_max_pages,
            "max_image_pixels": config.rag_ingest_max_image_pixels,
            "max_image_bytes": config.rag_ingest_max_image_bytes,
        },
        "entity_extraction": {
            "enabled": config.rag_entity_extraction_enabled,
            "profile_id": str(config.rag_entity_extraction_profile_id)
            if config.rag_entity_extraction_profile_id
            else None,
        },
        "graph": {
            "enabled": config.rag_graph_enabled,
            "promotion_policy": config.rag_graph_promotion_policy,
        },
    }


@app.post("/v1/ingestion/batches")
async def create_ingestion_batch(body: IngestionBatchRequest, request: Request):
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    scoped = _content_pool_for_tenant(pool, tenant_id)
    if scoped is None:
        raise HTTPException(503, detail="Database unavailable")
    config = await _effective_tenant_config(pool, tenant_id)
    try:
        batch = await ingestion_batches.create_ingestion_batch(
            scoped,
            ingestion_batches.IngestionBatchCreateRequest(
                tenant_id=tenant_id,
                batch_id=body.batch_id,
                collection=body.collection,
                files=[item.model_dump() for item in body.files],
            ),
            config=config,
        )
    except ingestion_batches.IngestionBatchError as exc:
        raise HTTPException(exc.status_code, detail={"reason": exc.reason}) from exc
    return ingestion_batches.status_payload(batch)


@app.get("/v1/ingestion/batches/{batch_id}")
async def get_ingestion_batch(batch_id: str, request: Request):
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    scoped = _content_pool_for_tenant(pool, tenant_id)
    if scoped is None:
        raise HTTPException(503, detail="Database unavailable")
    try:
        batch = await ingestion_batches.get_ingestion_batch(
            scoped, tenant_id=tenant_id, batch_id=batch_id
        )
    except ingestion_batches.IngestionBatchError as exc:
        raise HTTPException(exc.status_code, detail={"reason": exc.reason}) from exc
    payload = ingestion_batches.status_payload(batch)
    for item in payload["files"]:
        if item.get("job_id"):
            job = await _load_dashboard_ingestion_job(
                scoped, tenant_id=tenant_id, job_id=item["job_id"]
            )
            if job is not None:
                item["job"] = _dashboard_ingestion_job_payload(job)
                item["status"] = _public_dashboard_ingestion_status(job.status)
    return payload


class DocumentExtractionRequest(BaseModel):
    chunk_ids: list[uuid.UUID] | None = None


@app.post("/v1/ingestion/documents/{document_id}/extract")
async def extract_stored_document(
    document_id: uuid.UUID, body: DocumentExtractionRequest, request: Request
):
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    await _require_admin_or_owner_role(request, pool=pool)
    scoped = _content_pool_for_tenant(pool, tenant_id)
    if scoped is None:
        raise HTTPException(503, detail="Database unavailable")
    config = await _effective_tenant_config(pool, tenant_id)
    if not config.rag_entity_extraction_enabled:
        raise HTTPException(409, detail={"reason": "entity_extraction_disabled"})
    config, snapshot = await _capture_ingestion_config(scoped, tenant_id, config)
    async with scoped.acquire() as conn:
        document = await conn.fetchrow(
            "SELECT file_name, collection FROM rag_documents WHERE tenant_id=$1 AND id=$2",
            tenant_id,
            document_id,
        )
    if document is None:
        raise HTTPException(404, detail="Document not found")
    now = datetime.now(UTC).isoformat()
    job = IngestionJob(
        job_id=str(uuid.uuid4()),
        tenant_id=tenant_id,
        status="pending",
        current_stage="queued",
        file_name=document["file_name"] or str(document_id),
        file_type="stored_document",
        progress=0.0,
        stages=[],
        created_at=now,
        updated_at=now,
        content_status="ready",
        accepted_metadata={
            "operation": "entity_extraction",
            "document_id": str(document_id),
            "chunk_ids": [str(value) for value in body.chunk_ids]
            if body.chunk_ids is not None
            else None,
            "collection": document["collection"] or "general",
            "config_snapshot": snapshot,
            "canonical_source_uri": f"thr:document:{document_id}",
        },
    )
    await _persist_dashboard_ingestion_job(scoped, tenant_id=tenant_id, job=job)
    await _schedule_dashboard_ingestion_job(
        pool, job, DOCUMENT_STORAGE_DIR / "__entity_extraction__"
    )
    return {"job_id": job.job_id, "status": "pending", "job": _dashboard_ingestion_job_payload(job)}


@app.post("/api/ingest/jobs/{job_id}/retry")
async def retry_ingestion_job(job_id: str, request: Request):
    from triple_hybrid_rag.tenant import ConnectionBoundPool
    from triple_hybrid_rag.workflow_controls import retry_workflow_job

    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    scoped = _content_pool_for_tenant(pool, tenant_id)
    if scoped is None:
        raise HTTPException(503, detail="Database unavailable")
    async with scoped.acquire() as conn, conn.transaction():
        row = await conn.fetchrow(
            "SELECT * FROM rag_workflow_jobs WHERE tenant_id=$1 AND job_id=$2 "
            "AND workflow_name=$3 FOR UPDATE",
            tenant_id,
            job_id,
            DASHBOARD_INGESTION_WORKFLOW_NAME,
        )
        if row is None:
            raise HTTPException(404, detail="Job not found")
        if row["status"] != "failed" or (
            row["lease_expires_at"] is not None and row["lease_expires_at"] > datetime.now(UTC)
        ):
            raise HTTPException(409, detail={"reason": "ingestion_retry_conflict"})
        job = _dashboard_ingestion_job_row_to_model(row)
        bound = ConnectionBoundPool(conn)
        store = _dashboard_ingestion_workflow_store(bound)
        path = await ingestion_runtime.dashboard_ingestion_recovery_file_path(
            _dashboard_ingestion_runtime_deps(), job, store
        )
        if path is None:
            raise HTTPException(409, detail={"reason": "durable_upload_missing_or_changed"})
        child = await store.get(_dashboard_ingestion_canonical_job_id(job_id), tenant_id=tenant_id)
        if child is not None and child.status == "failed":
            if child.lease_expires_at and child.lease_expires_at > datetime.now(UTC):
                raise HTTPException(409, detail={"reason": "ingestion_child_lease_active"})
            await retry_workflow_job(bound, tenant_id=tenant_id, job_id=child.job_id)
        await retry_workflow_job(bound, tenant_id=tenant_id, job_id=job_id)
        job.status = "pending"
        job.current_stage = "queued"
        job.error = None
        job.terminal_result = None
        job.completed_at = None
        await _persist_dashboard_ingestion_job(bound, tenant_id=tenant_id, job=job)
    await _schedule_dashboard_ingestion_job(pool, job, path)
    return {"job": _dashboard_ingestion_job_payload(job)}


@app.post("/api/ingest/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    request: Request,
    file: Annotated[UploadFile, File(...)],
    batch_id: Annotated[str | None, Form()] = None,
    client_file_id: Annotated[str | None, Form()] = None,
    relative_path: Annotated[str | None, Form()] = None,
    collection: Annotated[str | None, Form()] = None,
):
    """Upload a file for multimodal ingestion."""
    raw_pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    scoped_pool = _content_pool_for_tenant(raw_pool, tenant_id)
    if scoped_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    original_filename = Path(file.filename or "upload").name or "upload"
    suffix = Path(original_filename).suffix.lower()
    supported = {f".{fmt}" for fmt in SUPPORTED_UPLOAD_FORMATS}

    if suffix in {".doc", ".xls"}:
        raise HTTPException(
            status_code=400,
            detail={
                "reason": "unsupported_legacy_office_format",
                "message": "Convert .doc to .docx or .xls to .xlsx before upload.",
                "extension": suffix,
                "supported": sorted(supported),
            },
        )

    if suffix not in supported:
        raise HTTPException(
            status_code=400,
            detail={
                "reason": "unsupported_file_type",
                "extension": suffix,
                "supported": sorted(supported),
            },
        )

    effective_config = await _effective_tenant_config(raw_pool, tenant_id)
    effective_config = await _effective_tenant_config(
        raw_pool, tenant_id, provider_kinds=_ingestion_provider_profile_kinds(effective_config)
    )
    _require_batch_client_file_pair(batch_id, client_file_id)
    if batch_id:
        try:
            batch = await ingestion_batches.get_ingestion_batch(
                scoped_pool, tenant_id=tenant_id, batch_id=batch_id
            )
            if collection is not None and collection != batch.collection:
                raise ingestion_batches.IngestionBatchConflictError(
                    "Collection differs from manifest", reason="batch_collection_conflict"
                )
            collection = batch.collection
        except ingestion_batches.IngestionBatchError as exc:
            raise HTTPException(exc.status_code, detail={"reason": exc.reason}) from exc
    try:
        relative_path = ingestion_batches.validate_relative_path(relative_path or original_filename)
    except ingestion_batches.IngestionBatchError as exc:
        raise HTTPException(exc.status_code, detail={"reason": exc.reason}) from exc
    if collection is not None and (
        not collection.strip() or len(collection) > 128 or any(c in collection for c in "\x00\r\n")
    ):
        raise HTTPException(422, detail={"reason": "invalid_collection"})
    effective_config, snapshot = await _capture_ingestion_config(
        scoped_pool, tenant_id, effective_config
    )
    max_upload_bytes = int(getattr(effective_config, "rag_ingest_max_file_bytes", 25 * 1024 * 1024))
    declared_size = getattr(file, "size", None)
    if declared_size is not None and int(declared_size) > max_upload_bytes:
        await file.close()
        raise HTTPException(
            status_code=413,
            detail={
                "reason": "upload_too_large",
                "message": f"File exceeds the configured upload limit of {max_upload_bytes} bytes.",
                "max_bytes": max_upload_bytes,
                "received_bytes": int(declared_size),
            },
        )

    # Generate unique filename (preserve original basename with UUID prefix)
    unique_filename = f"{uuid.uuid4()}_{original_filename}"

    # Save to temp upload dir for processing, enforcing the tenant effective limit
    file_path = UPLOAD_DIR / unique_filename
    bytes_written = 0
    try:
        with open(file_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                bytes_written += len(chunk)
                if bytes_written > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail={
                            "reason": "upload_too_large",
                            "message": f"File exceeds the configured upload limit of {max_upload_bytes} bytes.",
                            "max_bytes": max_upload_bytes,
                            "received_bytes": bytes_written,
                        },
                    )
                f.write(chunk)
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    # Also copy to persistent storage for later download
    persistent_path = DOCUMENT_STORAGE_DIR / unique_filename
    shutil.copy2(file_path, persistent_path)
    file_sha256 = _dashboard_ingestion_recovery_file_hash(persistent_path)

    # Detect file type for job
    from triple_hybrid_rag.ingestion.loaders import detect_file_type

    file_type = detect_file_type(file_path)

    # Create job
    job_id = str(uuid.uuid4())
    job = IngestionJob(
        job_id=job_id,
        tenant_id=tenant_id,
        status="pending",
        file_name=unique_filename,  # Store unique filename for later retrieval
        file_type=file_type.value,
        progress=0.0,
        stages=[],
        result={
            "durable_file_path": str(persistent_path),
            "canonical_source_uri": str(persistent_path),
            "file_sha256": file_sha256,
        },
        created_at=datetime.utcnow().isoformat(),
        updated_at=datetime.utcnow().isoformat(),
        current_stage="queued",
        accepted_metadata={
            "durable_file_path": str(persistent_path),
            "canonical_source_uri": str(persistent_path),
            "file_sha256": file_sha256,
            "original_filename": original_filename,
            "relative_path": relative_path,
            "size": bytes_written,
            "collection": collection or "general",
            "config_snapshot": snapshot,
            **({"batch_id": batch_id, "client_file_id": client_file_id} if batch_id else {}),
        },
    )
    if batch_id and client_file_id:
        try:
            admission = await ingestion_batches.admit_batch_file_upload(
                scoped_pool,
                tenant_id=tenant_id,
                batch_id=batch_id,
                client_file_id=client_file_id,
                file_sha256=file_sha256,
                size=bytes_written,
                name=original_filename,
                relative_path=relative_path,
                collection=collection,
                source_uri=str(persistent_path),
                dashboard_payload={"file_name": unique_filename, "file_type": file_type.value},
                dashboard_metadata={
                    "accepted_metadata": job.accepted_metadata,
                    "result": job.result,
                    "current_stage": "queued",
                    "progress": 0.0,
                    "stages": [],
                },
            )
        except ingestion_batches.IngestionBatchError as exc:
            file_path.unlink(missing_ok=True)
            persistent_path.unlink(missing_ok=True)
            raise HTTPException(exc.status_code, detail={"reason": exc.reason}) from exc
        if admission.existing:
            file_path.unlink(missing_ok=True)
            persistent_path.unlink(missing_ok=True)
            existing = await _load_dashboard_ingestion_job(
                scoped_pool, tenant_id=tenant_id, job_id=admission.job_id
            )
            return {
                "job_id": admission.job_id,
                "status": _public_dashboard_ingestion_status(admission.status),
                "existing": True,
                "job": _dashboard_ingestion_job_payload(existing) if existing else None,
            }
        job_id = job.job_id = admission.job_id
        job.accepted_metadata["collection"] = admission.collection
    else:
        await _persist_dashboard_ingestion_job(scoped_pool, tenant_id=tenant_id, job=job)
    file_path.unlink(missing_ok=True)
    ingestion_jobs[job_id] = job

    # Start background ingestion only after the accepted job is durable and leased.
    scheduled = await _schedule_dashboard_ingestion_job(
        raw_pool,
        job,
        persistent_path,
        source_uri=str(persistent_path),
    )
    return {
        "job_id": job_id,
        "status": "pending",
        "file_type": file_type.value,
        "file_name": original_filename,
        "scheduled": scheduled,
        "job": _dashboard_ingestion_job_payload(job),
    }


def _dashboard_ingestion_job_payload(job: IngestionJob) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "tenant_id": job.tenant_id,
        "status": _public_dashboard_ingestion_status(job.status),
        "file_name": job.accepted_metadata.get("original_filename") or job.file_name,
        "file_type": job.file_type,
        "progress": job.progress,
        "stages": [stage.model_dump(mode="json") for stage in job.stages],
        "result": job.result,
        "error": job.error,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        **job.model_dump(
            mode="json",
            include={
                "terminal_result",
                "current_stage",
                "counters",
                "attempt",
                "heartbeat_at",
                "completed_at",
                "content_status",
                "extraction_status",
                "graph_status",
                "entity_extraction_status",
                "entity_extraction_result",
                "entity_extraction_error",
            },
        ),
        "accepted_metadata": {
            key: value
            for key, value in job.accepted_metadata.items()
            if key not in {"config_snapshot", "provider_snapshot"}
        },
    }


async def get_ingestion_status_payload(
    job_id: str,
    *,
    request: Request | None = None,
    tenant_id: str | None = None,
    pool: Any = None,
) -> dict[str, Any]:
    """Return one ingestion job after resolving a tenant through the server."""

    raw_pool = pool if pool is not None else await _resolve_db_pool()
    if request is not None:
        resolved_tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
        scoped_pool = _content_pool_for_tenant(raw_pool, resolved_tenant_id)
        if scoped_pool is None:
            raise HTTPException(status_code=503, detail="Database unavailable")
        durable_job = await _load_dashboard_ingestion_job(
            scoped_pool, tenant_id=resolved_tenant_id, job_id=job_id
        )
        if durable_job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _dashboard_ingestion_job_payload(durable_job)
    if tenant_id is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    resolved_tenant_id = tenant_id.strip()
    if not resolved_tenant_id:
        raise HTTPException(status_code=400, detail="Tenant ID is required")

    scoped_pool = _content_pool_for_tenant(raw_pool, resolved_tenant_id)
    if scoped_pool is not None:
        durable_job = await _load_dashboard_ingestion_job(
            scoped_pool, tenant_id=resolved_tenant_id, job_id=job_id
        )
        if durable_job is not None:
            return _dashboard_ingestion_job_payload(durable_job)

    job = ingestion_jobs.get(job_id)
    if job is None or job.tenant_id != resolved_tenant_id:
        raise HTTPException(status_code=404, detail="Job not found")
    return _dashboard_ingestion_job_payload(job)


@app.get("/api/ingest/status/{job_id}")
async def get_ingestion_status(job_id: str, request: Request):
    """Get ingestion job status for the authenticated tenant."""

    return await get_ingestion_status_payload(job_id, request=request)


@app.get("/api/ingest/jobs")
async def list_ingestion_jobs(request: Request):
    """Project the durable parent contract consistently in list and detail views."""
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    scoped = _content_pool_for_tenant(pool, tenant_id)
    if scoped is not None:
        jobs = await _list_dashboard_ingestion_jobs(scoped, tenant_id=tenant_id)
    else:
        jobs = [job for job in ingestion_jobs.values() if job.tenant_id == tenant_id]
    return {"jobs": [_dashboard_ingestion_job_payload(job) for job in jobs]}


# ═══════════════════════════════════════════════════════════════════════════════
# RETRIEVAL
# ═══════════════════════════════════════════════════════════════════════════════


@app.post("/api/retrieve")
async def _api_retrieve(request: Request, query_request: QueryRequest):
    tenant_id = await _authorized_route_tenant(request, query_request.tenant_id)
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


async def retrieve(
    query_request: QueryRequest,
    tenant_id: str | None = None,
    pool: Any | None = None,
    policy_svc: Any | None = None,
):
    tenant = tenant_id or query_request.tenant_id
    result = await _run_canonical_query(
        DashboardRetrievalRequest(
            query=query_request.query,
            tenant_id=tenant,
            collection=query_request.collection,
            top_k=query_request.top_k,
            explain=True,
        ),
        None,
        pool,
        policy_svc,
    )
    return _canonical_to_legacy_retrieve(result)


# ═══════════════════════════════════════════════════════════════════════════════
# DATABASE BROWSING
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/api/database/stats")
async def get_database_stats(request: Request):
    """Get database statistics, filtered by authorized tenant."""
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    pool = _content_pool_for_tenant(pool, tenant_id)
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
            """
            SELECT COUNT(*)
            FROM rag_relations
            WHERE tenant_id = $1
              AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
            """,
            tenant_id,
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
    """List documents for the authenticated tenant selected by the request."""
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    db_pool = _content_pool_for_tenant(pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    try:
        rows = await db_pool.fetch(
            """
            SELECT d.id, d.tenant_id, d.file_name, d.collection, d.title,
                   d.ingestion_status, d.created_at, d.updated_at,
                   (
                       SELECT COUNT(*)
                       FROM rag_chunk_occurrences o
                       WHERE o.document_id = d.id AND o.tenant_id = d.tenant_id
                   ) + (
                       SELECT COUNT(*) FROM rag_child_chunks c
                       WHERE c.document_id = d.id AND c.tenant_id = d.tenant_id
                         AND NOT EXISTS (
                             SELECT 1 FROM rag_chunk_occurrences o
                             WHERE o.tenant_id = c.tenant_id AND o.document_id = d.id
                               AND o.chunk_id = c.id
                         )
                   ) as chunk_count
            FROM rag_documents d
            WHERE d.tenant_id = $3
            ORDER BY d.created_at DESC
            LIMIT $1 OFFSET $2
            """,
            limit,
            offset,
            tenant_id,
        )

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
    except Exception:
        logger.warning("Tenant document listing failed")
        raise HTTPException(status_code=503, detail="Document listing unavailable") from None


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
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid document ID format") from None

    try:
        pool = await _resolve_db_pool()
        tenant_id = await _authorized_route_tenant(request, pool=pool)
        db_pool = _content_pool_for_tenant(pool, tenant_id)
        if db_pool is None:
            raise HTTPException(status_code=503, detail="Database unavailable")

        async with db_pool.acquire() as conn:
            doc = await conn.fetchrow(
                "SELECT tenant_id, file_name, file_path FROM rag_documents WHERE id = $1 AND tenant_id = $2",
                doc_uuid,
                tenant_id,
            )

            if not doc or not _row_tenant_matches(doc, tenant_id):
                raise HTTPException(status_code=404, detail=_tenant_not_found_detail("document"))

            chunk_ids = await conn.fetch(
                "SELECT id FROM rag_child_chunks WHERE document_id = $1 AND tenant_id = $2",
                doc_uuid,
                tenant_id,
            )
            chunk_id_list = [row["id"] for row in chunk_ids]

            if chunk_id_list:
                await conn.execute(
                    "DELETE FROM rag_entity_mentions WHERE child_chunk_id = ANY($1::uuid[]) AND tenant_id = $2",
                    chunk_id_list,
                    tenant_id,
                )

            result = await conn.execute(
                "DELETE FROM rag_child_chunks WHERE document_id = $1 AND tenant_id = $2",
                doc_uuid,
                tenant_id,
            )
            deleted_children = int(result.split()[-1]) if result else 0

            result = await conn.execute(
                "DELETE FROM rag_parent_chunks WHERE document_id = $1 AND tenant_id = $2",
                doc_uuid,
                tenant_id,
            )
            deleted_parents = int(result.split()[-1]) if result else 0

            await conn.execute(
                "DELETE FROM rag_documents WHERE id = $1 AND tenant_id = $2", doc_uuid, tenant_id
            )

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

        file_deleted = False
        if doc["file_name"]:
            stored_file = DOCUMENT_STORAGE_DIR / doc["file_name"]
            if stored_file.exists():
                stored_file.unlink()
                file_deleted = True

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
    """Download the original uploaded document for the authenticated tenant."""
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid document ID format") from None

    try:
        pool = await _resolve_db_pool()
        tenant_id = await _authorized_route_tenant(request, pool=pool)
        db_pool = _content_pool_for_tenant(pool, tenant_id)
        if db_pool is None:
            raise HTTPException(status_code=503, detail="Database unavailable")

        doc = await db_pool.fetchrow(
            "SELECT tenant_id, file_name, file_path FROM rag_documents WHERE id = $1 AND tenant_id = $2",
            doc_uuid,
            tenant_id,
        )

        if not doc or not _row_tenant_matches(doc, tenant_id):
            raise HTTPException(status_code=404, detail=_tenant_not_found_detail("document"))

        if doc["file_name"]:
            stored_file = DOCUMENT_STORAGE_DIR / doc["file_name"]
            if stored_file.exists():
                return FileResponse(
                    path=str(stored_file),
                    filename=doc["file_name"],
                    media_type="application/octet-stream",
                )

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
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid document ID format") from None

    try:
        pool = await _resolve_db_pool()
        tenant_id = await _authorized_route_tenant(request, pool=pool)
        db_pool = _content_pool_for_tenant(pool, tenant_id)
        if db_pool is None:
            raise HTTPException(status_code=503, detail="Database unavailable")

        async with db_pool.acquire() as conn:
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
                raise HTTPException(status_code=404, detail=_tenant_not_found_detail("document"))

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

            child_chunks = await conn.fetch(
                """
                SELECT c.child_id AS id, c.occurrence_id, c.parent_id, c.document_id,
                       c.index_in_parent, c.text, content.token_count,
                       c.page, c.modality, c.content_hash,
                       (content.image_data IS NOT NULL) AS has_image
                FROM rag_retrieval_occurrences c
                JOIN rag_child_chunks content ON content.tenant_id=c.tenant_id AND content.id=c.child_id
                WHERE c.document_id = $1 AND c.tenant_id = $2
                ORDER BY c.index_in_document, c.occurrence_id
                """,
                doc_uuid,
                tenant_id,
            )

            chunk_ids = [row["id"] for row in child_chunks]
            entities_data = []
            relations_data = []

            if chunk_ids:
                entities_rows = await conn.fetch(
                    """
                    SELECT DISTINCT e.id, e.name, e.entity_type,
                           m.child_chunk_id, m.occurrence_id, m.parent_chunk_id, m.document_id,
                           m.extractor_id, m.extractor_version, m.model_id, m.model_revision,
                           m.char_start, m.char_end, m.confidence
                    FROM rag_entities e
                    JOIN rag_entity_mentions m ON m.entity_id = e.id AND m.tenant_id=e.tenant_id
                    WHERE m.document_id = $1 AND e.tenant_id = $2
                    ORDER BY e.entity_type, e.name
                    """,
                    doc_uuid,
                    tenant_id,
                )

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
                            "occurrence_id": str(row["occurrence_id"])
                            if row.get("occurrence_id")
                            else None,
                            "parent_id": str(row["parent_chunk_id"])
                            if row.get("parent_chunk_id")
                            else None,
                            "document_id": str(row.get("document_id") or doc_uuid),
                            "extractor_id": row.get("extractor_id"),
                            "extractor_version": row.get("extractor_version"),
                            "model_id": row.get("model_id"),
                            "model_revision": row.get("model_revision"),
                            "start_char": row["char_start"],
                            "end_char": row["char_end"],
                            "confidence": float(row["confidence"])
                            if row["confidence"] is not None
                            else None,
                        }
                    )
                entities_data = list(entity_map.values())

                entity_ids = [uuid.UUID(eid) for eid in entity_map]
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
                           OR r.object_entity_id = ANY($1::uuid[]))
                          AND r.tenant_id = $2
                          AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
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
                            "confidence": float(row["confidence"])
                            if row["confidence"] is not None
                            else None,
                        }
                        for row in relations_rows
                    ]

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
                    "occurrence_id": str(row["occurrence_id"])
                    if row.get("occurrence_id")
                    else None,
                    "document_id": str(doc_uuid),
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
async def get_chunk_image(chunk_id: str, request: Request):
    """
    Serve image data for a chunk visible to the authenticated tenant.
    Returns the raw image bytes as an image response.
    """
    from fastapi.responses import Response

    try:
        chunk_uuid = uuid.UUID(chunk_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid chunk ID format") from None

    try:
        pool = await _resolve_db_pool()
        tenant_id = await _authorized_route_tenant(request, pool=pool)
        db_pool = _content_pool_for_tenant(pool, tenant_id)
        if db_pool is None:
            raise HTTPException(status_code=503, detail="Database unavailable")

        row = await db_pool.fetchrow(
            """
            SELECT image_data, modality
            FROM rag_child_chunks
            WHERE id = $1 AND tenant_id = $2
            """,
            chunk_uuid,
            tenant_id,
        )

        if not row:
            raise HTTPException(status_code=404, detail="Chunk not found")

        if not row["image_data"]:
            raise HTTPException(status_code=404, detail="No image data for this chunk")

        return Response(
            content=bytes(row["image_data"]),
            media_type="image/png",
            headers={"Cache-Control": "max-age=3600"},
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/database/entities")
async def list_entities(
    request: Request, limit: int = 50, offset: int = 0, entity_type: str | None = None
):
    """List entities for the authenticated tenant selected by the request."""
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    db_pool = _content_pool_for_tenant(pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    try:
        if entity_type:
            rows = await db_pool.fetch(
                """
                SELECT e.id, e.tenant_id, e.name, e.entity_type, e.created_at,
                       (SELECT COUNT(*) FROM rag_entity_mentions m WHERE m.entity_id = e.id) as mention_count
                FROM rag_entities e
                WHERE e.tenant_id = $3 AND e.entity_type = $4
                ORDER BY mention_count DESC
                LIMIT $1 OFFSET $2
                """,
                limit,
                offset,
                tenant_id,
                entity_type,
            )
        else:
            rows = await db_pool.fetch(
                """
                SELECT e.id, e.tenant_id, e.name, e.entity_type, e.created_at,
                       (SELECT COUNT(*) FROM rag_entity_mentions m WHERE m.entity_id = e.id) as mention_count
                FROM rag_entities e
                WHERE e.tenant_id = $3
                ORDER BY mention_count DESC
                LIMIT $1 OFFSET $2
                """,
                limit,
                offset,
                tenant_id,
            )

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
    Returns nodes and edges for the authenticated tenant.
    """
    try:
        pool = await _resolve_db_pool()
        tenant_id = await _authorized_route_tenant(request, pool=pool)
        db_pool = _content_pool_for_tenant(pool, tenant_id)
        if db_pool is None:
            raise HTTPException(status_code=503, detail="Database unavailable")

        async with db_pool.acquire() as conn:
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

            entity_ids = [row["id"] for row in entities]
            relations = []
            if entity_ids:
                relations = await conn.fetch(
                    """
                    SELECT r.id, r.subject_entity_id, r.object_entity_id, r.relation_type, r.confidence
                    FROM rag_relations r
                    WHERE r.subject_entity_id = ANY($1::uuid[])
                      AND r.object_entity_id = ANY($1::uuid[])
                      AND r.tenant_id = $2
                      AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
                    """,
                    entity_ids,
                    tenant_id,
                )

        nodes = [
            {
                "id": str(row["id"]),
                "name": row["name"],
                "type": row["entity_type"],
                "mentions": row["mention_count"] or 0,
            }
            for row in entities
        ]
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
    try:
        entity_uuid = uuid.UUID(entity_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid entity ID format") from None

    try:
        pool = await _resolve_db_pool()
        tenant_id = await _authorized_route_tenant(request, pool=pool)
        db_pool = _content_pool_for_tenant(pool, tenant_id)
        if db_pool is None:
            raise HTTPException(status_code=503, detail="Database unavailable")

        async with db_pool.acquire() as conn:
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
                raise HTTPException(status_code=404, detail=_tenant_not_found_detail("entity"))

            # Get mention count and sample mentions
            mentions = await conn.fetch(
                """
            SELECT m.child_chunk_id, m.occurrence_id, m.parent_chunk_id, m.document_id,
                   m.char_start, m.char_end, m.confidence, o.page,
                   m.extractor_id, m.extractor_version, m.model_id, m.model_revision,
                   c.text as chunk_text, d.file_name
            FROM rag_entity_mentions m
            JOIN rag_child_chunks c ON c.id = m.child_chunk_id AND c.tenant_id=m.tenant_id
            JOIN rag_documents d ON d.id = m.document_id AND d.tenant_id=m.tenant_id
            LEFT JOIN rag_chunk_occurrences o ON o.id=m.occurrence_id AND o.tenant_id=m.tenant_id
            WHERE m.entity_id = $1 AND m.tenant_id = $2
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
            JOIN rag_entities te ON te.id = r.object_entity_id AND te.tenant_id=r.tenant_id
            WHERE r.subject_entity_id = $1
              AND r.tenant_id = $2
              AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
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
            JOIN rag_entities se ON se.id = r.subject_entity_id AND se.tenant_id=r.tenant_id
            WHERE r.object_entity_id = $1
              AND r.tenant_id = $2
              AND COALESCE(r.metadata #>> '{obsidian,stale}', 'false') != 'true'
        """,
                entity_uuid,
                tenant_id,
            )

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
                    "occurrence_id": str(row["occurrence_id"])
                    if row.get("occurrence_id")
                    else None,
                    "parent_id": str(row["parent_chunk_id"])
                    if row.get("parent_chunk_id")
                    else None,
                    "document_id": str(row["document_id"]) if row.get("document_id") else None,
                    "page": row.get("page"),
                    "extractor_version": row.get("extractor_version"),
                    "char_start": row["char_start"],
                    "char_end": row["char_end"],
                    "confidence": float(row["confidence"])
                    if row["confidence"] is not None
                    else None,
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
                        "confidence": float(row["confidence"])
                        if row["confidence"] is not None
                        else None,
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
                        "confidence": float(row["confidence"])
                        if row["confidence"] is not None
                        else None,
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
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    db_pool = _content_pool_for_tenant(pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    status = request.query_params.get("status")

    try:
        conditions = ["c.tenant_id = $1"]
        filters: list[Any] = [tenant_id]
        if status and status != "all":
            filters.append(status)
            conditions.append(f"c.status = ${len(filters)}")
        where = f"WHERE {' AND '.join(conditions)}"
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT c.id, c.tenant_id, c.claim_id, c.claim_text, c.status, c.confidence,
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
        return {
            "claims": [
                {
                    "claim_id": str(_row_get(r, "claim_id") or r["id"]),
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
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    db_pool = _content_pool_for_tenant(pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")

    try:
        async with db_pool.acquire() as conn:
            if hasattr(conn, "fetchrow"):
                claim_row = await conn.fetchrow(
                    """
                    SELECT id, claim_id
                    FROM rag_claims
                    WHERE tenant_id = $1 AND (claim_id = $2 OR id::text = $2)
                    """,
                    tenant_id,
                    claim_id,
                )
                if claim_row is None:
                    return {"evidence": [], "citations": []}
                internal_claim_id = claim_row["id"]
            else:
                internal_claim_id = uuid.UUID(claim_id)

            evidence_rows = await conn.fetch(
                """
                SELECT el.id, el.evidence_id, el.document_id, el.chunk_id, el.occurrence_id, el.span_start, el.span_end,
                       el.evidence_text, el.confidence, el.checksum, el.created_at
                FROM rag_evidence_links el
                JOIN rag_claim_links cl ON cl.evidence_id = el.id
                WHERE cl.claim_id = $1::uuid AND el.tenant_id = $2 AND cl.tenant_id = $2
                """,
                internal_claim_id,
                tenant_id,
            )

            citation_rows = await conn.fetch(
                """
                SELECT ac.id, ac.citation_label, ac.text_snippet, ac.evidence_id,
                       ac.created_at, el.document_id, el.chunk_id, el.page_no, ac.occurrence_id
                FROM rag_answer_citations ac
                JOIN rag_evidence_links el ON el.id = ac.evidence_id
                JOIN rag_claim_links cl ON cl.evidence_id = el.id
                WHERE cl.claim_id = $1::uuid AND el.tenant_id = $2 AND cl.tenant_id = $2
                """,
                internal_claim_id,
                tenant_id,
            )

        return {
            "evidence": [
                {
                    "evidence_id": str(_row_get(r, "evidence_id") or r["id"]),
                    "claim_id": claim_id,
                    "document_id": str(r["document_id"]) if r["document_id"] else None,
                    "chunk_id": str(r["chunk_id"]) if r["chunk_id"] else None,
                    "quote_text": r["evidence_text"] or "",
                    "occurrence_id": str(_row_get(r, "occurrence_id"))
                    if _row_get(r, "occurrence_id") is not None
                    else None,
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
                    "occurrence_id": str(_row_get(r, "occurrence_id"))
                    if _row_get(r, "occurrence_id") is not None
                    else None,
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                }
                for r in citation_rows
            ],
        }
    except Exception:
        return {"evidence": [], "citations": []}


@app.get("/api/provenance/claim-chains")
async def list_claim_chains(request: Request):
    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    db_pool = _content_pool_for_tenant(pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    claim_id_filter = request.query_params.get("claim_id")

    try:
        conditions: list[str] = ["cc.tenant_id = $1"]
        params: list[Any] = [tenant_id]

        if claim_id_filter:
            params.append(claim_id_filter)
            conditions.append(
                f"(cc.claim_id::text = ${len(params)} OR cc.related_claim_id::text = ${len(params)}"
                f" OR cc.source_claim_id = ${len(params)} OR cc.target_claim_id = ${len(params)}"
                f" OR cc.chain_id = ${len(params)})"
            )

        where_clause = " AND ".join(conditions)

        rows = await db_pool.fetch(
            f"""
            SELECT cc.id, cc.claim_id, cc.chain_id, cc.source_claim_id, cc.target_claim_id,
                   c1.claim_text AS claim_text,
                   cc.related_claim_id, c2.claim_text AS related_claim_text,
                   cc.link_type, cc.confidence, cc.created_at
            FROM rag_claim_chains cc
            LEFT JOIN rag_claims c1 ON c1.id = cc.claim_id AND c1.tenant_id = cc.tenant_id
            LEFT JOIN rag_claims c2 ON c2.id = cc.related_claim_id AND c2.tenant_id = cc.tenant_id
            WHERE {where_clause}
            ORDER BY cc.created_at DESC
            """,
            *params,
        )

        return {
            "chains": [
                {
                    "chain_id": str(_row_get(r, "chain_id") or r["id"]),
                    "claim_id": str(_row_get(r, "source_claim_id") or r["claim_id"]),
                    "claim_text": r["claim_text"] or "",
                    "related_claim_id": str(_row_get(r, "target_claim_id") or r["related_claim_id"])
                    if (_row_get(r, "target_claim_id") or r["related_claim_id"])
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


async def get_tenant_id(request: Request) -> str:
    """Dependency-compatible tenant resolver for v1 routes and test overrides."""

    raw_pool = _db_pool if _db_pool is not None else await _resolve_db_pool()
    return await _authorized_route_tenant(request, pool=raw_pool)


async def get_policy_svc() -> Any:
    """Dependency-compatible policy service resolver for v1 tests."""

    return _policy_service


def _iso_value(value: Any) -> str | None:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def _claim_payload(row: Any, *, chain_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    evidence_ids = _row_get(row, "evidence_ids", []) or []
    if not isinstance(evidence_ids, list):
        evidence_ids = []
    payload = {
        "claim_id": str(_row_get(row, "claim_id") or _row_get(row, "id") or ""),
        "tenant_id": str(_row_get(row, "tenant_id") or ""),
        "claim_text": _row_get(row, "claim_text", "") or "",
        "normalized_claim_text": _row_get(row, "normalized_claim_text", "") or "",
        "source_document_id": str(_row_get(row, "source_document_id"))
        if _row_get(row, "source_document_id")
        else None,
        "source_chunk_id": str(_row_get(row, "source_chunk_id"))
        if _row_get(row, "source_chunk_id")
        else None,
        "source_span_id": _row_get(row, "source_span_id"),
        "occurrence_id": str(_row_get(row, "occurrence_id"))
        if _row_get(row, "occurrence_id") is not None
        else None,
        "evidence_ids": [str(evidence_id) for evidence_id in evidence_ids],
        "source_checksum": _row_get(row, "source_checksum"),
        "extractor_id": _row_get(row, "extractor_id"),
        "extractor_version": _row_get(row, "extractor_version"),
        "compiler_model": _row_get(row, "compiler_model"),
        "model_id": _row_get(row, "model_id"),
        "provider": _row_get(row, "provider"),
        "provider_version": _row_get(row, "provider_version"),
        "extraction_strategy": _row_get(row, "extraction_strategy"),
        "confidence": float(_row_get(row, "confidence", 0.0) or 0.0),
        "review_status": _row_get(row, "review_status", "pending_review"),
        "supersedes_claim_id": _row_get(row, "supersedes_claim_id"),
        "contradicts_claim_id": _row_get(row, "contradicts_claim_id"),
        "metadata": _plain_metadata_dict(_row_get(row, "metadata", {})),
        "created_at": _iso_value(_row_get(row, "created_at")),
        "updated_at": _iso_value(_row_get(row, "updated_at")),
        "evidence": [],
        "citations": [],
        "evidence_state": "no_evidence" if not evidence_ids else "missing_evidence",
    }
    if chain_summary is not None:
        payload["chain_summary"] = chain_summary
    return payload


async def _fetch_claim_by_public_id(conn: Any, tenant_id: str, claim_id: str) -> Any | None:
    """Resolve public textual claim IDs while preserving internal UUID joins."""

    try:
        row = await conn.fetchrow(
            "SELECT * FROM rag_claims WHERE tenant_id = $1 AND claim_id = $2",
            tenant_id,
            claim_id,
        )
        if row is not None:
            return row
    except Exception:
        pass

    try:
        claim_uuid = uuid.UUID(claim_id)
    except ValueError:
        return None
    return await conn.fetchrow(
        "SELECT * FROM rag_claims WHERE tenant_id = $1 AND id = $2",
        tenant_id,
        claim_uuid,
    )


def _claim_internal_uuid(row: Any, public_claim_id: str, tenant_id: str) -> uuid.UUID:
    raw_id = _row_get(row, "id")
    if raw_id is not None:
        if isinstance(raw_id, uuid.UUID):
            return raw_id
        try:
            return uuid.UUID(str(raw_id))
        except ValueError:
            pass
    for key in ("claim_uuid", "internal_id"):
        raw_id = _row_get(row, key)
        if raw_id is not None:
            if isinstance(raw_id, uuid.UUID):
                return raw_id
            try:
                return uuid.UUID(str(raw_id))
            except ValueError:
                pass
    try:
        return uuid.UUID(public_claim_id)
    except ValueError:
        return uuid.uuid5(
            uuid.NAMESPACE_URL, f"triple-hybrid-rag:claim:{tenant_id}:{public_claim_id}"
        )


def _provenance_evidence_payload(row: Any) -> dict[str, Any]:
    metadata = _plain_metadata_dict(_row_get(row, "metadata", {}))
    evidence_id = str(_row_get(row, "evidence_id"))
    text = metadata.get("quote") or _row_get(row, "chunk_text", "") or ""
    return {
        "evidence_id": evidence_id,
        "document_id": str(_row_get(row, "document_id")) if _row_get(row, "document_id") else None,
        "chunk_id": str(_row_get(row, "chunk_id")) if _row_get(row, "chunk_id") else None,
        "occurrence_id": str(_row_get(row, "occurrence_id"))
        if _row_get(row, "occurrence_id") is not None
        else None,
        "text": text,
        "quote_text": text,
        "weight": float(_row_get(row, "weight", 0.0) or 0.0),
        "citation_label": _row_get(row, "citation_label"),
        "source_title": _row_get(row, "source_title") or _row_get(row, "source_file_name"),
    }


def _provenance_citation_payload(row: Any) -> dict[str, Any]:
    evidence = _provenance_evidence_payload(row)
    return {
        "evidence_id": evidence["evidence_id"],
        "label": evidence["citation_label"] or "[candidate]",
        "document_id": evidence["document_id"],
        "chunk_id": evidence["chunk_id"],
        "occurrence_id": evidence["occurrence_id"],
        "quoted_text": evidence["text"],
        "source_title": evidence["source_title"],
    }


def _claim_chain_link_payload(row: Any) -> dict[str, Any]:
    metadata = {
        key: value
        for key, value in _plain_metadata_dict(_row_get(row, "metadata", {})).items()
        if key != "hidden_evidence_spans"
    }
    return {
        "chain_id": str(_row_get(row, "chain_id") or _row_get(row, "id") or ""),
        "source_claim_id": str(_row_get(row, "source_claim_id") or _row_get(row, "claim_id") or ""),
        "target_claim_id": str(
            _row_get(row, "target_claim_id") or _row_get(row, "related_claim_id") or ""
        ),
        "link_type": _row_get(row, "link_type", "supports"),
        "status_effect": _row_get(row, "status_effect"),
        "source_type": _row_get(row, "source_type"),
        "source_event_id": _row_get(row, "source_event_id"),
        "reviewer_subject_id": _row_get(row, "reviewer_subject_id"),
        "confidence": float(_row_get(row, "confidence", 0.0) or 0.0),
        "metadata": metadata,
        "created_at": _iso_value(_row_get(row, "created_at")),
    }


def _claim_chain_summary(
    claim_id: str,
    chain_rows: list[Any],
    *,
    cursor: int = 0,
    page_size: int = 50,
) -> dict[str, Any]:
    links = [_claim_chain_link_payload(row) for row in chain_rows]
    incoming_all = sorted(
        [link for link in links if link["target_claim_id"] == claim_id],
        key=lambda link: (link.get("created_at") or "", link.get("chain_id") or ""),
    )
    status_rank = {"invalidates": 0, "supersedes": 1, "contradicts": 2}
    incoming = sorted(
        incoming_all,
        key=lambda link: (
            status_rank.get(str(link.get("link_type")), 99),
            link.get("created_at") or "",
            link.get("chain_id") or "",
        ),
    )
    outgoing_all = sorted(
        [link for link in links if link["source_claim_id"] == claim_id],
        key=lambda link: (link.get("chain_id") or "", link.get("created_at") or ""),
    )
    outgoing_page = outgoing_all[cursor : cursor + page_size]
    next_cursor = cursor + page_size if cursor + page_size < len(outgoing_all) else None
    invalidators = [
        link["source_claim_id"] for link in incoming if link["link_type"] == "invalidates"
    ]
    superseders = [
        link["source_claim_id"] for link in incoming if link["link_type"] == "supersedes"
    ]
    disputed_by = [
        link["source_claim_id"] for link in incoming if link["link_type"] == "contradicts"
    ]
    lifecycle_status = "active"
    if invalidators:
        lifecycle_status = "invalidated"
    elif superseders:
        lifecycle_status = "superseded"
    elif disputed_by:
        lifecycle_status = "disputed"
    current_claim_id = superseders[0] if superseders else claim_id
    return {
        "current_claim_id": current_claim_id,
        "lifecycle_status": lifecycle_status,
        "superseded_by": superseders[0] if superseders else None,
        "disputed_by": disputed_by,
        "invalidated_by": invalidators,
        "incoming": incoming,
        "outgoing": outgoing_page,
        "depth": 2,
        "has_more": next_cursor is not None,
        "next_cursor": str(next_cursor) if next_cursor is not None else None,
    }


@app.get("/v1/provenance/claims")
async def v1_list_claims(
    request: Request,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    db_pool: Annotated[Any, Depends(get_db_pool)],
) -> dict[str, Any]:
    if db_pool is None:
        return {"api_version": "v1", "claims": []}
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    async with db_pool.acquire() as conn:
        rows = await conn.fetch("SELECT * FROM rag_claims WHERE tenant_id = $1", tenant_id)
    return {"api_version": "v1", "claims": [_claim_payload(row) for row in rows]}


@app.put("/v1/provenance/claims/{claim_id}")
async def v1_put_claim(
    claim_id: str,
    body: dict[str, Any],
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    db_pool: Annotated[Any, Depends(get_db_pool)],
) -> dict[str, Any]:
    if db_pool is None:
        raise HTTPException(status_code=503, detail="provenance repository unavailable")
    metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
    evidence_ids = body.get("evidence_ids") if isinstance(body.get("evidence_ids"), list) else []
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    async with db_pool.acquire() as conn:
        from triple_hybrid_rag.provenance import validate_claim_occurrence_reference

        try:
            await validate_claim_occurrence_reference(
                conn,
                tenant_id=tenant_id,
                occurrence_id=body.get("occurrence_id"),
                document_id=body.get("source_document_id"),
                chunk_id=body.get("source_chunk_id"),
            )
        except ValueError as exc:
            raise HTTPException(422, detail={"reason": "invalid_claim_occurrence"}) from exc
        row = await conn.fetchrow(
            """
            INSERT INTO rag_claims (
                claim_id, tenant_id, claim_text, normalized_claim_text,
                source_document_id, source_chunk_id, source_span_id, evidence_ids,
                source_checksum, extractor_id, extractor_version, compiler_model,
                model_id, provider, provider_version, extraction_strategy,
                confidence, review_status, supersedes_claim_id, contradicts_claim_id,
                metadata, occurrence_id
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22::uuid)
            ON CONFLICT (tenant_id, claim_id) DO UPDATE SET
                claim_text = EXCLUDED.claim_text,
                normalized_claim_text = EXCLUDED.normalized_claim_text,
                source_document_id = EXCLUDED.source_document_id,
                source_chunk_id = EXCLUDED.source_chunk_id,
                source_span_id = EXCLUDED.source_span_id,
                occurrence_id = EXCLUDED.occurrence_id,
                evidence_ids = EXCLUDED.evidence_ids,
                source_checksum = EXCLUDED.source_checksum,
                extractor_id = EXCLUDED.extractor_id,
                extractor_version = EXCLUDED.extractor_version,
                compiler_model = EXCLUDED.compiler_model,
                model_id = EXCLUDED.model_id,
                provider = EXCLUDED.provider,
                provider_version = EXCLUDED.provider_version,
                extraction_strategy = EXCLUDED.extraction_strategy,
                confidence = EXCLUDED.confidence,
                review_status = EXCLUDED.review_status,
                supersedes_claim_id = EXCLUDED.supersedes_claim_id,
                contradicts_claim_id = EXCLUDED.contradicts_claim_id,
                metadata = EXCLUDED.metadata,
                updated_at = now()
            RETURNING *
            """,
            claim_id,
            tenant_id,
            body.get("claim_text", ""),
            body.get("normalized_claim_text", ""),
            body.get("source_document_id"),
            body.get("source_chunk_id"),
            body.get("source_span_id"),
            evidence_ids,
            body.get("source_checksum"),
            body.get("extractor_id"),
            body.get("extractor_version"),
            body.get("compiler_model"),
            body.get("model_id"),
            body.get("provider"),
            body.get("provider_version"),
            body.get("extraction_strategy"),
            float(body.get("confidence", 0.0) or 0.0),
            body.get("review_status", "pending_review"),
            body.get("supersedes_claim_id"),
            body.get("contradicts_claim_id"),
            json.dumps(metadata),
            body.get("occurrence_id"),
        )
    return {"api_version": "v1", "claim": _claim_payload(row)}


@app.get("/v1/provenance/claims/{claim_id}")
async def v1_get_claim(
    claim_id: str,
    request: Request,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    db_pool: Annotated[Any, Depends(get_db_pool)],
    cursor: int = 0,
) -> dict[str, Any]:
    if db_pool is None:
        raise HTTPException(status_code=404, detail="claim not found")
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    async with db_pool.acquire() as conn:
        row = await _fetch_claim_by_public_id(conn, tenant_id, claim_id)
        if row is None:
            raise HTTPException(status_code=404, detail="claim not found")
        payload = _claim_payload(row)
        evidence_ids = payload["evidence_ids"]
        evidence_rows = []
        if evidence_ids:
            evidence_rows = await conn.fetch(
                "SELECT * FROM rag_evidence_links WHERE tenant_id = $1 AND evidence_id = ANY($2::text[])",
                tenant_id,
                evidence_ids,
            )
        chain_rows = await conn.fetch(
            "SELECT * FROM rag_claim_chains WHERE tenant_id = $1",
            tenant_id,
        )
    evidence = [_provenance_evidence_payload(evidence_row) for evidence_row in evidence_rows]
    payload["evidence"] = evidence
    payload["citations"] = [
        _provenance_citation_payload(evidence_row) for evidence_row in evidence_rows
    ]
    if evidence:
        payload["evidence_state"] = "linked"
    elif evidence_ids:
        payload["evidence_state"] = "missing_evidence"
    else:
        payload["evidence_state"] = "no_evidence"
    payload["chain_summary"] = _claim_chain_summary(claim_id, chain_rows, cursor=max(cursor, 0))
    return {"api_version": "v1", "claim": payload}


@app.post("/v1/provenance/claims/{claim_id}/links")
async def v1_link_claim(
    claim_id: str,
    body: dict[str, Any],
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    db_pool: Annotated[Any, Depends(get_db_pool)],
) -> dict[str, Any]:
    if db_pool is None:
        raise HTTPException(status_code=503, detail="provenance repository unavailable")
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    owner_type = str(body.get("owner_type") or "")
    owner_id = str(body.get("owner_id") or "")
    if owner_type != "candidate_fact":
        raise HTTPException(status_code=422, detail="unsupported owner type")
    async with db_pool.acquire() as conn:
        claim = await _fetch_claim_by_public_id(conn, tenant_id, claim_id)
        if claim is None:
            raise HTTPException(status_code=404, detail="claim not found")
        internal_claim_id = _claim_internal_uuid(claim, claim_id, tenant_id)
        owner = await conn.fetchrow(
            "SELECT * FROM rag_candidate_facts WHERE tenant_id = $1 AND fact_id = $2",
            tenant_id,
            owner_id,
        )
        if owner is None:
            raise HTTPException(status_code=404, detail="candidate fact owner not found")
        link_id = f"claim-link:{tenant_id}:{owner_type}:{owner_id}:{claim_id}:supports"
        row = await conn.fetchrow(
            """
            INSERT INTO rag_claim_links (
                link_id, tenant_id, owner_type, owner_id, claim_id, link_type,
                weight, metadata, public_claim_id
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8::jsonb,$9)
            ON CONFLICT (tenant_id, link_id) DO UPDATE SET
                owner_type = EXCLUDED.owner_type,
                owner_id = EXCLUDED.owner_id,
                claim_id = EXCLUDED.claim_id,
                public_claim_id = EXCLUDED.public_claim_id,
                link_type = EXCLUDED.link_type,
                weight = EXCLUDED.weight,
                metadata = EXCLUDED.metadata
            RETURNING *
            """,
            link_id,
            tenant_id,
            owner_type,
            owner_id,
            internal_claim_id,
            str(body.get("link_type") or "supports"),
            float(body.get("weight", 1.0) or 1.0),
            json.dumps(body.get("metadata") if isinstance(body.get("metadata"), dict) else {}),
            claim_id,
        )
    return {
        "api_version": "v1",
        "claim_link": {
            "link_id": str(_row_get(row, "link_id", link_id)),
            "tenant_id": tenant_id,
            "owner_type": owner_type,
            "owner_id": owner_id,
            "claim_id": claim_id,
            "link_type": _row_get(row, "link_type", "supports"),
        },
    }


def create_ontology_suggestion_repository(pool: Any) -> AsyncDBOntologySuggestionRepository:
    return AsyncDBOntologySuggestionRepository(pool)


async def _sample_ontology_induction_chunks(
    pool: Any,
    *,
    tenant_id: str,
    collection: str | None,
    limit: int,
) -> list[ChildChunk]:
    if pool is None:
        return []
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, parent_id, document_id, tenant_id, text
            FROM rag_chunks
            WHERE tenant_id = $1
            ORDER BY created_at DESC
            LIMIT $2
            """,
            tenant_id,
            limit,
        )
    chunks: list[ChildChunk] = []
    for row in rows:
        try:
            chunks.append(
                ChildChunk(
                    id=_row_get(row, "id"),
                    parent_id=_row_get(row, "parent_id"),
                    document_id=_row_get(row, "document_id"),
                    tenant_id=tenant_id,
                    text=_row_get(row, "text", "") or "",
                )
            )
        except Exception:
            continue
    return chunks


class _NoopOntologyInductionExtractor:
    def __init__(self, *, repository: Any) -> None:
        self.repository = repository

    async def extract(self, chunks: list[ChildChunk]) -> Any:
        return type(
            "OntologyInductionResult",
            (),
            {"status": "completed", "fallback_used": True, "warnings": []},
        )()


def create_ontology_induction_extractor(*, config: Any, repository: Any) -> Any:
    return _NoopOntologyInductionExtractor(repository=repository)


def _ontology_suggestion_payload(suggestion: OntologySuggestion) -> dict[str, Any]:
    return {
        "id": str(suggestion.id),
        "tenant_id": suggestion.tenant_id,
        "label": suggestion.label,
        "label_kind": suggestion.label_kind.value,
        "normalized_label": suggestion.normalized_label,
        "definition": suggestion.definition,
        "examples": list(suggestion.examples),
        "confidence": float(suggestion.confidence),
        "status": suggestion.status.value,
        "source": suggestion.source.value,
        "source_chunk_id": suggestion.source_chunk_id,
        "ontology_version": suggestion.ontology_version,
        "metadata": dict(suggestion.metadata),
        "domain": suggestion.domain,
        "created_at": _iso_value(suggestion.created_at),
        "updated_at": _iso_value(suggestion.updated_at),
    }


@app.get("/v1/ontology/suggestions")
async def v1_list_ontology_suggestions(
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    db_pool: Annotated[Any, Depends(get_db_pool)],
    status: str | None = None,
) -> dict[str, Any]:
    repository = create_ontology_suggestion_repository(db_pool)
    suggestions = await repository.list_suggestions(tenant_id, status=status)
    return {
        "api_version": "v1",
        "suggestions": [_ontology_suggestion_payload(suggestion) for suggestion in suggestions],
    }


class OntologyReviewRequest(BaseModel):
    reason: str = ""


@app.post("/v1/ontology/suggestions/{suggestion_id}/approve")
async def v1_approve_ontology_suggestion(
    suggestion_id: str,
    body: OntologyReviewRequest,
    request: Request,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    db_pool: Annotated[Any, Depends(get_db_pool)],
) -> dict[str, Any]:
    repository = create_ontology_suggestion_repository(db_pool)
    suggestion = await repository.update_status(
        tenant_id=tenant_id,
        suggestion_id=suggestion_id,
        status=OntologySuggestionStatus.APPROVED,
        actor=_subject_from_request(request),
        reason=body.reason,
    )
    if suggestion is None:
        raise HTTPException(status_code=404, detail="ontology suggestion not found")
    return {"api_version": "v1", "suggestion": _ontology_suggestion_payload(suggestion)}


@app.get("/v1/ontology/labels")
async def v1_ontology_labels(
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    db_pool: Annotated[Any, Depends(get_db_pool)],
) -> dict[str, Any]:
    repository = create_ontology_suggestion_repository(db_pool)
    suggestions = await repository.list_suggestions(
        tenant_id, status=OntologySuggestionStatus.APPROVED
    )
    return {
        "api_version": "v1",
        "entity_labels": sorted(
            suggestion.label
            for suggestion in suggestions
            if suggestion.label_kind == OntologySuggestionLabelKind.ENTITY
        ),
        "relation_labels": sorted(
            suggestion.label
            for suggestion in suggestions
            if suggestion.label_kind == OntologySuggestionLabelKind.RELATION
        ),
    }


class OntologyInduceRequest(BaseModel):
    collection: str | None = None
    sample_limit: int = Field(default=20, ge=1, le=100)


@app.post("/v1/ontology/suggestions/induce")
async def v1_induce_ontology_suggestions(
    body: OntologyInduceRequest,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    db_pool: Annotated[Any, Depends(get_db_pool)],
) -> dict[str, Any]:
    config = _get_runtime_settings()
    collection = body.collection or "general"
    policy = {"decision": "allow", "reason": "allowed"}
    if _policy_service is not None:
        collection_policy = _policy_service.resolve_collection_policy(
            tenant_id=tenant_id,
            collection=collection,
            tenant_config=getattr(_policy_service, "_tenant_configs", {}).get(tenant_id, {}),
        )
        provider = str(getattr(config, "rag_llm_provider", "local")).lower()
        if collection_policy.is_sensitive and provider in {"openai", "jina", "cohere", "mistral"}:
            raise HTTPException(
                status_code=403,
                detail={"reason": "sensitive_external_provider_blocked"},
            )
    repository = create_ontology_suggestion_repository(db_pool)
    chunks = await _sample_ontology_induction_chunks(
        db_pool,
        tenant_id=tenant_id,
        collection=collection,
        limit=body.sample_limit,
    )
    extractor = create_ontology_induction_extractor(config=config, repository=repository)
    await extractor.extract(chunks)
    suggestions = await repository.list_suggestions(
        tenant_id, status=OntologySuggestionStatus.PENDING
    )
    return {
        "api_version": "v1",
        "sampled_chunks": len(chunks),
        "policy": policy,
        "suggestions": [_ontology_suggestion_payload(suggestion) for suggestion in suggestions],
    }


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
        "occurrence_id": str(_row_get(row, "occurrence_id"))
        if _row_get(row, "occurrence_id") is not None
        else None,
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
        "occurrence_id": str(_row_get(row, "occurrence_id"))
        if _row_get(row, "occurrence_id") is not None
        else None,
        "quote_text": _metadata_dict(_row_get(row, "metadata", {})).get("quote")
        or _row_get(row, "chunk_text", ""),
        "weight": float(_row_get(row, "weight", 0.0) or 0.0),
    }


def _citation_payload(row: Any) -> dict[str, Any]:
    return {
        "label": _row_get(row, "citation_label", "[candidate]"),
        "document_id": str(_row_get(row, "document_id")) if _row_get(row, "document_id") else None,
        "chunk_id": str(_row_get(row, "chunk_id")) if _row_get(row, "chunk_id") else None,
        "occurrence_id": str(_row_get(row, "occurrence_id"))
        if _row_get(row, "occurrence_id") is not None
        else None,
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
            SELECT c.*, l.owner_id, l.link_type
            FROM rag_claim_links l
            JOIN rag_claims c ON c.tenant_id = l.tenant_id
              AND (c.claim_id = l.public_claim_id OR c.id = l.claim_id)
            WHERE l.tenant_id = $1
              AND l.owner_type = $2
              AND l.owner_id = ANY($3::text[])
              AND l.link_type = ANY($4::text[])
            """,
            tenant_id,
            "candidate_fact",
            owner_ids,
            ["supports", "contradicts", "supersedes", "invalidates"],
        )
    except Exception as exc:
        raise HTTPException(503, detail={"reason": "claim_context_unavailable"}) from exc
    claims_by_owner: dict[str, list[Any]] = {}
    evidence_ids: set[str] = set()
    for claim in claim_rows:
        owner_id = str(_row_get(claim, "owner_id"))
        claims_by_owner.setdefault(owner_id, []).append(claim)
        for evidence_id in _row_get(claim, "evidence_ids", []) or []:
            evidence_ids.add(str(evidence_id))
    metadata_claim_ids_by_owner = {
        fact["fact_id"]: {str(claim_id) for claim_id in fact.get("claim_ids", []) if str(claim_id)}
        for fact in facts
    }
    linked_claim_ids_by_owner = {
        owner_id: {str(_row_get(claim, "claim_id")) for claim in claims}
        for owner_id, claims in claims_by_owner.items()
    }
    missing_claim_ids = sorted(
        {
            claim_id
            for owner_id, claim_ids in metadata_claim_ids_by_owner.items()
            for claim_id in claim_ids - linked_claim_ids_by_owner.get(owner_id, set())
        }
    )
    if missing_claim_ids:
        try:
            fallback_claim_rows = await conn.fetch(
                """
                SELECT * FROM rag_claims
                WHERE tenant_id = $1 AND claim_id = ANY($2::text[])
                """,
                tenant_id,
                missing_claim_ids,
            )
        except Exception as exc:
            raise HTTPException(503, detail={"reason": "claim_context_unavailable"}) from exc
        fallback_claims_by_id = {
            str(_row_get(claim, "claim_id")): claim for claim in fallback_claim_rows
        }
        for owner_id, claim_ids in metadata_claim_ids_by_owner.items():
            for claim_id in sorted(claim_ids):
                claim = fallback_claims_by_id.get(claim_id)
                if claim is None:
                    continue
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
        except Exception as exc:
            raise HTTPException(503, detail={"reason": "claim_evidence_unavailable"}) from exc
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
                    "occurrence_id": str(_row_get(claim, "occurrence_id"))
                    if _row_get(claim, "occurrence_id") is not None
                    else None,
                    "metadata": _plain_metadata_dict(_row_get(claim, "metadata", {})),
                    "evidence_state": "linked" if claim_evidence else "missing",
                    "evidence": [_evidence_payload(row) for row in claim_evidence],
                    "citations": [_citation_payload(row) for row in claim_evidence],
                }
            )
        fact["claim_ids"] = sorted(claim_ids)
        fact["claims"] = claim_payloads


# Pool dependency stubs — tests override these via dependency_overrides
def _config_value(
    config: Any,
    key: str,
    default: Any = None,
    overrides: dict[str, Any] | None = None,
) -> Any:
    if overrides and key in overrides:
        return overrides[key]
    return getattr(config, key, default)


def _redacted(value: Any) -> str | None:
    return "<redacted>" if value else None


def _redact_database_url(value: str) -> str:
    parsed = urlparse(str(value))
    if parsed.password is None:
        return str(value)
    username = parsed.username or ""
    host = parsed.hostname or ""
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    redacted_netloc = f"{username}:<redacted>@{host}" if username else host
    return urlunparse((parsed.scheme, redacted_netloc, parsed.path, "", "", ""))


def _identity_database_url(config: Any) -> str | None:
    value = getattr(config, "auth_database_url", None)
    if value:
        return str(value)
    return _bootstrap.dashboard_environment_value(
        "THR_AUTH_DATABASE_URL"
    ) or _bootstrap.dashboard_environment_value("AUTH_DATABASE_URL")


async def _call_dependency_override(func: Any) -> Any:
    value = func()
    if hasattr(value, "__await__"):
        value = await value
    return value


async def _require_identity_mutation_pool() -> Any:
    if _identity_pool is not None:
        return _identity_pool
    for dependency in (get_db_pool, get_optional_db_pool):
        override = app.dependency_overrides.get(dependency)
        if override is None:
            continue
        pool = await _call_dependency_override(override)
        if _is_dashboard_test_pool(pool):
            return pool
    raise HTTPException(status_code=503, detail="Identity database unavailable")


def _sanitize_endpoint_url_for_storage(endpoint_url: str | None) -> str | None:
    if not endpoint_url:
        return endpoint_url
    parsed = urlparse(endpoint_url)
    if parsed.username or parsed.password:
        raise ValueError("provider endpoint URL must not include credentials")
    host = parsed.hostname or ""
    netloc = host.lower()
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urlunparse((parsed.scheme.lower(), netloc, parsed.path.rstrip("/"), "", "", ""))


async def _record_runtime_config_audit_event(
    conn: Any,
    *,
    tenant_id: str,
    action: str,
    config_keys: list[str],
    actor: str,
    outcome: str = "succeeded",
) -> None:
    now = datetime.now(UTC)
    event_id = f"runtime-config-{action}-{uuid.uuid4()}"
    payload = {"tenant_id": tenant_id, "config_keys": config_keys, "actor": actor}
    await conn.execute(
        """
        INSERT INTO rag_audit_events (
            id, tenant_id, event_type, target_table, actor, payload, created_at,
            event_id, action, resource_type, resource_id, outcome, metadata
        ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
        """,
        str(uuid.uuid4()),
        tenant_id,
        f"runtime_config_{action}",
        "rag_runtime_config_overrides",
        actor,
        json.dumps(payload),
        now,
        event_id,
        f"runtime_config_{action}",
        "runtime_config",
        ",".join(config_keys),
        outcome,
        json.dumps(payload),
    )


@asynccontextmanager
async def _runtime_config_transaction(conn: Any):
    transaction = getattr(conn, "transaction", None)
    if callable(transaction):
        async with transaction():
            yield
    else:
        yield


def _runtime_config_persistence_failure(exc: Exception) -> dict[str, Any]:
    logger.warning("Runtime config persistence unavailable: %s", type(exc).__name__)
    return {
        "mode": ConfigOverrideStore.persistence_mode,
        "persisted": False,
        "durable": False,
        "applied": False,
        "reason": "persistence_unavailable",
        "error": exc.__class__.__name__,
    }


def _require_persisted_runtime_config(result: object) -> None:
    payload = result if isinstance(result, dict) else {}
    if payload.get("persisted") is not True or payload.get("applied") is not True:
        raise HTTPException(
            status_code=503,
            detail={"reason": "config_persistence_unavailable", "persistence": payload},
        )


def _validate_loaded_runtime_config_overrides(overrides: dict[str, Any]) -> dict[str, Any]:
    if not overrides:
        return {}
    metadata = _filter_mutable_config_metadata(_build_config_metadata())
    accepted, errors = _validate_legacy_config_updates(get_settings(), overrides, metadata)
    if errors:
        raise HTTPException(
            status_code=503,
            detail={
                "reason": "invalid_runtime_config_overrides",
                "errors": errors,
            },
        )
    return accepted


async def _persist_runtime_config_overrides(
    pool: DashboardDBPool | None,
    *,
    tenant_id: str,
    overrides: dict[str, Any],
    actor: str = "dashboard-admin",
    expires_at: object | None = None,
) -> dict[str, Any]:
    if pool is None:
        return {
            "mode": ConfigOverrideStore.persistence_mode,
            "persisted": False,
            "durable": False,
            "applied": False,
            "reason": "persistence_unavailable",
        }
    persisted_keys: list[str] = []
    try:
        async with pool.acquire() as conn:
            async with _runtime_config_transaction(conn):
                for key, value in overrides.items():
                    if key in _DANGEROUS_RUNTIME_CONFIG_KEYS:
                        raise ValueError(f"Invalid runtime configuration key: {key}")
                    if _is_secret_config_key(key):
                        continue
                    if not _is_mutable_config_key(key):
                        raise ValueError(f"Invalid runtime configuration key: {key}")
                    await conn.execute(
                        """
                        INSERT INTO rag_runtime_config_overrides (
                            tenant_id, config_key, value_json, metadata, set_by, expires_at
                        ) VALUES ($1,$2,$3,$4,$5,$6)
                        ON CONFLICT (tenant_id, config_key) DO UPDATE SET
                            value_json = EXCLUDED.value_json,
                            metadata = EXCLUDED.metadata,
                            set_by = EXCLUDED.set_by,
                            expires_at = EXCLUDED.expires_at,
                            updated_at = now()
                        """,
                        tenant_id,
                        key,
                        json.dumps(value),
                        json.dumps({"actor": actor}),
                        actor,
                        expires_at,
                    )
                    persisted_keys.append(key)
                if persisted_keys:
                    await _record_runtime_config_audit_event(
                        conn,
                        tenant_id=tenant_id,
                        action="update",
                        config_keys=persisted_keys,
                        actor=actor,
                    )
    except Exception as exc:
        return _runtime_config_persistence_failure(exc)
    return {
        "mode": "postgres_runtime_overrides",
        "persisted": bool(persisted_keys),
        "durable": bool(persisted_keys),
        "applied": bool(persisted_keys),
        "persisted_keys": persisted_keys,
    }


async def _load_runtime_config_overrides(
    pool: DashboardDBPool | None,
    *,
    fail_on_unavailable: bool = False,
    tenant_id: str,
) -> dict[str, Any]:
    if pool is None:
        return {}
    try:
        overrides = await load_tenant_runtime_config_overrides(
            pool,
            tenant_id=tenant_id,
            base_config=get_settings(),
            fail_on_unavailable=fail_on_unavailable,
        )
    except RuntimeConfigOverrideError as exc:
        raise HTTPException(status_code=503, detail={"reason": exc.reason}) from exc
    return _validate_loaded_runtime_config_overrides(overrides)


async def _persist_provider_readiness_snapshot(
    pool: DashboardDBPool,
    *,
    tenant_id: str,
    readiness: dict[str, Any],
) -> dict[str, Any]:
    payload = _redact_readiness_payload(readiness)
    payload["endpoint_url"] = _sanitize_endpoint_url_for_storage(payload.get("endpoint_url"))
    snapshot = {
        **payload,
        "snapshot_id": f"readiness-{uuid.uuid4()}",
        "tenant_id": tenant_id,
    }
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO rag_provider_readiness_snapshots (
                snapshot_id, tenant_id, provider_kind, provider_name, collection,
                ready, status, endpoint_url, payload, metadata
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9::jsonb,$10::jsonb)
            """,
            snapshot["snapshot_id"],
            tenant_id,
            payload.get("provider_kind"),
            payload.get("provider_name"),
            payload.get("collection"),
            bool(payload.get("ready", False)),
            payload.get("status"),
            payload.get("endpoint_url"),
            json.dumps(payload, default=str),
            json.dumps({"redacted": True}),
        )
    return snapshot


async def _latest_provider_readiness_snapshot(
    pool: DashboardDBPool,
    *,
    tenant_id: str,
    provider_kind: str,
    provider_name: str,
    collection: str | None = None,
) -> dict[str, Any] | None:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT *
            FROM rag_provider_readiness_snapshots
            WHERE tenant_id = $1 AND provider_kind = $2 AND provider_name = $3
            ORDER BY created_at DESC
            LIMIT 1
            """,
            tenant_id,
            provider_kind,
            provider_name,
        )
    if row is None:
        return None
    payload = dict(_row_get(row, "payload", {}) or {})
    payload.update(
        {
            "snapshot_id": _row_get(row, "snapshot_id"),
            "tenant_id": _row_get(row, "tenant_id"),
            "provider_kind": _row_get(row, "provider_kind"),
            "provider_name": _row_get(row, "provider_name"),
            "collection": _row_get(row, "collection"),
            "ready": _row_get(row, "ready"),
            "status": _row_get(row, "status"),
            "endpoint_url": _row_get(row, "endpoint_url"),
        }
    )
    return payload


async def _ensure_default_eval_gates(pool: DashboardDBPool, *, tenant_id: str) -> None:
    async with pool.acquire() as conn:
        for name, required_for in {
            "retrieval_quality": ["query"],
            "grounding": ["answer"],
        }.items():
            await conn.execute(
                """
                INSERT INTO rag_eval_gates (
                    gate_id, tenant_id, name, status, required_for, metrics, metadata
                ) VALUES ($1,$2,$3,$4,$5,$6,$7)
                ON CONFLICT (tenant_id, name) DO NOTHING
                """,
                f"{tenant_id}:{name}",
                tenant_id,
                name,
                "not_configured",
                required_for,
                {},
                {},
            )


async def _list_eval_gates(pool: DashboardDBPool, *, tenant_id: str) -> list[dict[str, Any]]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT *
            FROM rag_eval_gates
            WHERE tenant_id = $1
            ORDER BY name
            """,
            tenant_id,
        )
    return [
        {
            "gate_id": _row_get(row, "gate_id"),
            "tenant_id": _row_get(row, "tenant_id"),
            "name": _row_get(row, "name"),
            "status": _row_get(row, "status"),
            "required_for": _row_get(row, "required_for", []) or [],
            "latest_run_id": _row_get(row, "latest_run_id"),
            "metrics": _row_get(row, "metrics", {}) or {},
            "metadata": _row_get(row, "metadata", {}) or {},
            "updated_at": _iso_or_none(_row_get(row, "updated_at")),
        }
        for row in rows
    ]


async def _ensure_dashboard_schema(pool: object) -> None:
    """Compatibility hook; the Beta dashboard never mutates database schema.

    Deployments that opt into durable dashboard extensions must provision their
    versioned migrations outside the application process.  Keeping this hook as
    a no-op preserves callers while preventing startup-time DDL.
    """

    _ = pool


def _redact_readiness_payload(readiness: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in readiness.items():
        if _is_secret_config_key(key):
            payload[key] = "<redacted>"
        elif key == "endpoint_url":
            payload[key] = _sanitize_endpoint_url_for_storage(
                value if isinstance(value, str) else None
            )
        elif isinstance(value, dict):
            payload[key] = _redact_readiness_payload(value)
        else:
            payload[key] = value
    return payload


def _runtime_config_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            loaded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(loaded) if isinstance(loaded, dict) else {}
    return {}


def _runtime_config_audit_rows_from_event(row: Any) -> list[dict[str, Any]]:
    payload = _runtime_config_json_object(_row_get(row, "payload"))
    metadata = _runtime_config_json_object(_row_get(row, "metadata"))
    merged = {**payload, **metadata}
    keys_value = merged.get("config_keys")
    if isinstance(keys_value, str):
        keys = [key.strip() for key in keys_value.split(",") if key.strip()]
    elif isinstance(keys_value, list):
        keys = [str(key) for key in keys_value if str(key)]
    else:
        resource_id = str(_row_get(row, "resource_id") or "")
        keys = [key.strip() for key in resource_id.split(",") if key.strip()]
    action = str(_row_get(row, "action") or _row_get(row, "event_type") or "")
    actor = str(_row_get(row, "actor") or merged.get("actor") or "")
    tenant_id = str(_row_get(row, "tenant_id") or merged.get("tenant_id") or "")
    set_at = _row_get(row, "set_at", _row_get(row, "created_at"))
    base_id = str(_row_get(row, "event_id") or _row_get(row, "id") or uuid.uuid4())
    records: list[dict[str, Any]] = []
    for key in keys:
        records.append(
            {
                "id": f"{base_id}:{key}",
                "tenant_id": tenant_id,
                "config_key": key,
                "old_value": None,
                "new_value": None,
                "actor": actor,
                "set_at": set_at,
                "expires_at": None,
                "action": action,
            }
        )
    return records


async def _get_runtime_config_audit_history(*args: object, **kwargs: object) -> list[object]:
    pool: Any = args[0] if args else kwargs.get("pool")
    tenant_id = str(kwargs.get("tenant_id") or "default")
    if pool is None:
        return []
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, tenant_id, event_type, actor, payload, created_at AS set_at,
                       event_id, action, resource_type, resource_id, outcome, metadata
                FROM rag_audit_events
                WHERE tenant_id = $1
                  AND target_table = 'rag_runtime_config_overrides'
                  AND COALESCE(action, event_type) IN ('runtime_config_update', 'runtime_config_reset')
                ORDER BY created_at DESC, id DESC
                LIMIT 100
                """,
                tenant_id,
            )
    except Exception as exc:
        logger.warning("Runtime config audit history unavailable: %s", type(exc).__name__)
        return []
    records: list[object] = []
    for row in rows:
        records.extend(_runtime_config_audit_rows_from_event(row))
    return records


async def _clear_runtime_config_overrides(
    pool: DashboardDBPool | None,
    *,
    tenant_id: str,
    config_keys: list[str],
    actor: str = "dashboard-admin",
) -> dict[str, Any]:
    if pool is None:
        return {
            "mode": ConfigOverrideStore.persistence_mode,
            "persisted": False,
            "durable": False,
            "applied": False,
            "reason": "persistence_unavailable",
        }
    if not config_keys:
        return {
            "mode": "postgres_runtime_overrides",
            "persisted": True,
            "durable": True,
            "applied": True,
            "cleared_keys": [],
        }
    try:
        async with pool.acquire() as conn:
            async with _runtime_config_transaction(conn):
                rows = await conn.fetch(
                    """
                    DELETE FROM rag_runtime_config_overrides
                    WHERE tenant_id = $1 AND config_key = ANY($2::text[])
                    RETURNING config_key
                    """,
                    tenant_id,
                    config_keys,
                )
                cleared_keys = [str(_row_get(row, "config_key")) for row in rows]
                if cleared_keys:
                    await _record_runtime_config_audit_event(
                        conn,
                        tenant_id=tenant_id,
                        action="reset",
                        config_keys=cleared_keys,
                        actor=actor,
                    )
    except Exception as exc:
        return _runtime_config_persistence_failure(exc)
    return {
        "mode": "postgres_runtime_overrides",
        "persisted": True,
        "durable": True,
        "applied": True,
        "cleared_keys": cleared_keys,
    }


def _is_secret_config_key(key: str) -> bool:
    lowered = key.lower()
    if lowered == "rag_ner_max_output_tokens":
        return False
    if "chunk" in lowered:
        return False
    if lowered.endswith("database_url"):
        return True
    return any(token in lowered for token in ("api_key", "secret", "token", "password"))


def _header_auth_fallback_enabled(pool: Any | None = None) -> bool:
    return bool(getattr(app.state, "allow_header_auth_fallback", False)) or _is_dashboard_test_pool(
        pool
    )


def _route_tenant(request: Request, fallback: str = "default") -> str:
    tenant_id = (request.headers.get("X-Tenant-ID") or fallback).strip() or fallback
    if (
        _policy_service is not None
        and request.headers.get("X-Tenant-ID")
        and _header_auth_fallback_enabled()
    ):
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


def _is_dashboard_test_pool(pool: Any | None) -> bool:
    if pool is None:
        return False
    if isinstance(pool, _DashboardLegacyAsyncpgTestPool):
        return True
    module = str(pool.__class__.__module__)
    return (
        module.startswith("dashboard.backend.tests")
        or module.startswith("test_")
        or module in {"unittest.mock", "review_queue_api_helpers"}
    )


def _is_fixture_database_url(value: Any) -> bool:
    if str(value) == "postgresql://fixture":
        return True
    try:
        import asyncpg

        connect_module = str(getattr(getattr(asyncpg, "connect", None), "__module__", ""))
        return connect_module.startswith("dashboard.backend.tests") or connect_module.startswith(
            "test_"
        )
    except Exception:
        return False


class _DashboardLegacyAsyncpgTestPool:
    """Adapter for tests that monkeypatch asyncpg.connect instead of dependency pools."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def acquire(self) -> Any:
        pool = self

        class _AcquireContext:
            conn: Any | None = None

            async def __aenter__(self) -> Any:
                import asyncpg

                self.conn = await asyncpg.connect(pool.database_url)
                return self.conn

            async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
                if self.conn is not None and hasattr(self.conn, "close"):
                    await self.conn.close()

        return _AcquireContext()

    async def fetch(self, query: str, *args: Any, **kwargs: Any) -> Any:
        async with self.acquire() as conn:
            return await conn.fetch(query, *args, **kwargs)

    async def fetchrow(self, query: str, *args: Any, **kwargs: Any) -> Any:
        async with self.acquire() as conn:
            return await conn.fetchrow(query, *args, **kwargs)

    async def fetchval(self, query: str, *args: Any, **kwargs: Any) -> Any:
        async with self.acquire() as conn:
            return await conn.fetchval(query, *args, **kwargs)

    async def execute(self, query: str, *args: Any, **kwargs: Any) -> Any:
        async with self.acquire() as conn:
            return await conn.execute(query, *args, **kwargs)


async def _authorized_route_tenant(
    request: Request | None,
    fallback: str = "default",
    *,
    pool: Any | None = None,
) -> str:
    """Resolve a tenant selector and require server-side membership for real DB pools."""

    if request is None:
        return fallback
    headers = getattr(request, "headers", {}) or {}
    query_params = getattr(request, "query_params", {}) or {}
    selected_tenant = headers.get("X-Tenant-ID") or query_params.get("tenant_id")
    raw_pool = pool.raw_pool if isinstance(pool, TenantScopedPool) else pool
    raw_pool = raw_pool or _db_pool
    if raw_pool is not None and not hasattr(raw_pool, "acquire"):
        raw_pool = None
    tenant_id = (selected_tenant or fallback).strip() or fallback
    allowed_header = headers.get("X-Subject-Tenants")
    has_real_pool = raw_pool is not None and not _is_dashboard_test_pool(raw_pool)
    if (
        _policy_service is not None
        and selected_tenant
        and not has_real_pool
        and _header_auth_fallback_enabled(raw_pool)
    ):
        allowed_tenants = {
            part.strip() for part in (allowed_header or "").split(",") if part.strip()
        }
        if "*" not in allowed_tenants and tenant_id not in allowed_tenants:
            raise HTTPException(
                status_code=403,
                detail={"reason": "subject_tenant_not_allowed", "tenant_id": tenant_id},
            )
    elif allowed_header and has_real_pool:
        allowed_tenants = {part.strip() for part in allowed_header.split(",") if part.strip()}
        if "*" not in allowed_tenants and tenant_id not in allowed_tenants:
            raise HTTPException(
                status_code=403,
                detail={"reason": "subject_tenant_not_allowed", "tenant_id": tenant_id},
            )
    if raw_pool is None or _is_dashboard_test_pool(raw_pool):
        if _header_auth_fallback_enabled(raw_pool):
            return tenant_id
        authenticated_user = await get_current_user(request)
        tenant_id = (
            selected_tenant or authenticated_user.tenant_id or fallback
        ).strip() or fallback
        request.state.auth_user = await verify_tenant_access(tenant_id, authenticated_user)
        return tenant_id
    user = getattr(getattr(request, "state", None), "auth_user", None)
    try:
        user_uuid = uuid.UUID(str(getattr(user, "user_id", "")))
    except (TypeError, ValueError):
        user = await get_current_user(request)
        if user is None:
            raise HTTPException(status_code=401, detail="Not authenticated") from None
        user = cast(Any, user)
        try:
            user_uuid = uuid.UUID(str(user.user_id))
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=401, detail="Not authenticated — invalid session user"
            ) from exc
    user = cast(Any, user)
    tenant_id = (selected_tenant or user.tenant_id or fallback).strip() or fallback
    async with raw_pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT role FROM rag_user_tenant_memberships WHERE user_id = $1::uuid AND tenant_id = $2",
            user_uuid,
            tenant_id,
        )
    if row is None:
        raise HTTPException(status_code=403, detail="Access denied to this tenant")
    user.tenant_id = tenant_id
    user.roles = [str(_row_get(row, "role", "member"))]
    request.state.auth_user = user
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


def _require_stored_tenant_id(row: Any, *, resource: str) -> str:
    tenant_id = str(_row_get(row, "tenant_id") or "").strip()
    if not tenant_id:
        raise ValueError(f"{resource} row is missing tenant_id")
    return tenant_id


def _row_tenant_matches(row: Any, tenant_id: str) -> bool:
    return str(_row_get(row, "tenant_id", "")) == tenant_id


def _content_pool_for_tenant(pool: Any | None, tenant_id: str) -> Any | None:
    if pool is None:
        return None
    if not hasattr(pool, "acquire"):
        return pool
    if isinstance(pool, TenantScopedPool):
        return pool.for_tenant(tenant_id)
    if _is_dashboard_test_pool(pool):
        return pool
    return TenantScopedPool(pool, tenant_id)


def _dashboard_memory_store_factory(**kwargs: Any) -> object:
    factory = getattr(app.state, "memory_store_factory", None)
    if factory is not None:
        return factory(**kwargs)
    from triple_hybrid_rag.providers import create_memory_store  # noqa: PLC0415

    return create_memory_store(**kwargs)


def _retrieval_provider_profile_kinds(config: RAGConfig) -> tuple[str, ...]:
    kinds: list[str] = []
    if bool(getattr(config, "rag_semantic_enabled", False)):
        kinds.append("embedding")
    if bool(getattr(config, "rag_rerank_enabled", False)):
        kinds.append("reranker")
    return tuple(kinds)


def _agent_runtime_provider_profile_kinds(config: RAGConfig) -> tuple[str, ...]:
    return (*_retrieval_provider_profile_kinds(config), "llm")


def _ingestion_provider_profile_kinds(config: RAGConfig) -> tuple[str, ...]:
    kinds = ["embedding"]
    if bool(getattr(config, "rag_ocr_enabled", False)) or bool(
        getattr(config, "rag_multimodal_embedding_enabled", False)
    ):
        kinds.append("ocr")
    if bool(getattr(config, "rag_entity_extraction_enabled", False)) and not getattr(
        config, "rag_entity_extraction_profile_id", None
    ):
        kinds.append("llm")
    return tuple(kinds)


def _request_executes_agent_runtime(request: Request) -> bool:
    if request.method.upper() != "POST":
        return False
    path = request.url.path.rstrip("/")
    if path in {
        "/v1/agents/workforce",
        "/v1/agents/adversarial",
        "/v1/agents/loop",
        "/v1/agents/dual-platform/runs",
    }:
        return True
    return (
        path.startswith("/v1/agents/workforce/")
        or path.startswith("/v1/agents/adversarial/")
        or path.startswith("/v1/agents/loop/")
    ) and path.endswith("/resume")


async def _effective_tenant_config(
    pool: Any | None,
    tenant_id: str,
    *,
    provider_kinds: tuple[str, ...] | None = (),
) -> RAGConfig:
    config = get_settings()
    scoped_pool = _content_pool_for_tenant(pool, tenant_id)
    persisted_overrides: dict[str, Any] = {}
    if scoped_pool is not None and hasattr(scoped_pool, "acquire"):
        persisted_overrides = await _load_runtime_config_overrides(
            scoped_pool,
            fail_on_unavailable=True,
            tenant_id=tenant_id,
        )
    update: dict[str, Any] = {}
    if pool is None or _is_dashboard_test_pool(pool):
        update.update(_runtime_config_overrides)
    update.update(persisted_overrides)
    candidate = config.model_dump(mode="python")
    candidate.update(update)
    try:
        from dashboard.backend.provider_runtime import (
            validated_config_with_fields_set,
        )  # noqa: PLC0415

        effective = validated_config_with_fields_set(
            candidate,
            set(getattr(config, "model_fields_set", set())) | set(update),
            normalize_local_vrag_query_planner=False,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=503,
            detail={"reason": "invalid_runtime_config_overrides"},
        ) from exc

    selected_provider_kinds = (
        _retrieval_provider_profile_kinds(effective) if provider_kinds is None else provider_kinds
    )
    if not selected_provider_kinds:
        from dashboard.backend.provider_runtime import (
            validated_config_with_fields_set,
        )  # noqa: PLC0415

        return validated_config_with_fields_set(
            effective.model_dump(mode="python"),
            set(getattr(effective, "model_fields_set", set())),
        )

    from dashboard.backend.provider_runtime import (
        hydrate_effective_provider_profiles,
    )  # noqa: PLC0415

    return await hydrate_effective_provider_profiles(
        effective, scoped_pool, tenant_id, selected_provider_kinds
    )


async def _authorize_memory_request(request: Request) -> AuthorizedMemoryContext:
    raw_pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    scoped_pool = _content_pool_for_tenant(raw_pool, tenant_id)
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is None and _header_auth_fallback_enabled(raw_pool):
        subject_id = _subject_from_request(request, fallback="test-subject")
        session_id = "header-auth-fallback"
    else:
        if user is None:
            user = await get_current_user(request)
        user = cast(Any, user)
        subject_id = str(user.user_id)
        session_id = str(getattr(user, "session_id", "memory-api"))
    effective_config = await _effective_tenant_config(raw_pool, tenant_id)
    workflow_pool = await _resolve_workflow_pool(raw_pool, tenant_id, effective_config)
    return AuthorizedMemoryContext(
        config=effective_config,
        tenant_id=tenant_id,
        subject_id=subject_id,
        pool=workflow_pool or scoped_pool,
        provider_metadata={"content_pool": scoped_pool},
        context_id=f"memory-api:{session_id}",
    )


app.state.memory_authorize_request = _authorize_memory_request
app.include_router(
    build_memory_router(
        _authorize_memory_request,
        store_factory=_dashboard_memory_store_factory,
    )
)


async def _authorize_answer_filing_request(request: Request) -> AuthorizedAnswerFilingContext:
    context = await _authorize_memory_request(request)
    user = getattr(request.state, "auth_user", None)
    roles = {str(role).lower() for role in getattr(user, "roles", [])}
    if user is None and _header_auth_fallback_enabled(_db_pool):
        roles = {
            role.strip().lower()
            for role in (request.headers.get("X-Subject-Roles") or "").split(",")
        }
    writes = request.method == "DELETE" or (
        request.method == "POST" and not request.url.path.endswith("/search")
    )
    return AuthorizedAnswerFilingContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=(context.provider_metadata or {}).get("content_pool") or context.pool,
        filing_allowed=not writes
        or bool(roles.intersection({"owner", "admin", "member", "editor"})),
    )


app.include_router(build_answer_filing_router(_authorize_answer_filing_request))


async def _dashboard_workforce_executor_factory(**kwargs: Any) -> object:
    factory = getattr(app.state, "workforce_executor_factory", None)
    if factory is not None:
        result = factory(**kwargs)
        return await result if inspect.isawaitable(result) else result
    metadata = dict(kwargs.pop("metadata", {}) or {})
    policy_service = kwargs.pop("policy_service", None) or _policy_service
    collection_is_sensitive = False
    if policy_service is not None:
        context = await policy_service.resolve_context(
            requested_tenant_id=kwargs["tenant_id"],
            collection=kwargs["collection"],
            subject=SubjectContext(
                subject_id=kwargs["subject_id"], allowed_tenant_ids=(kwargs["tenant_id"],)
            ),
        )
        collection_is_sensitive = context.collection_policy.is_sensitive
    return workforce_runtime.build_dashboard_workforce_executor(
        **kwargs,
        policy_service=policy_service,
        collection_is_sensitive=collection_is_sensitive,
        llm_provider_factory=metadata.get("llm_provider_factory")
        or getattr(app.state, "workforce_llm_provider_factory", None),
        retrieval_service_factory=metadata.get("retrieval_service_factory")
        or getattr(app.state, "workforce_retrieval_service_factory", None),
        graph_payload_builder=metadata.get("graph_payload_builder")
        or getattr(app.state, "workforce_graph_payload_builder", None),
        checkpoint_store=metadata.get("checkpoint_store")
        or getattr(app.state, "workforce_checkpoint_store", None),
        metadata=metadata,
    )


async def _dashboard_dual_platform_executor_factory(**kwargs: Any) -> object:
    factory = getattr(app.state, "dual_platform_executor_factory", None)
    if factory is not None:
        result = factory(**kwargs)
        return await result if inspect.isawaitable(result) else result
    metadata = dict(kwargs.pop("metadata", {}) or {})
    policy_service = kwargs.pop("policy_service", None) or _policy_service
    collection_is_sensitive = False
    if policy_service is not None:
        context = await policy_service.resolve_context(
            requested_tenant_id=kwargs["tenant_id"],
            collection=kwargs["collection"],
            subject=SubjectContext(
                subject_id=kwargs["subject_id"], allowed_tenant_ids=(kwargs["tenant_id"],)
            ),
        )
        collection_is_sensitive = context.collection_policy.is_sensitive
    from dashboard.backend.dual_platform_runtime import (
        build_dashboard_dual_platform_executor,
    )  # noqa: PLC0415

    return build_dashboard_dual_platform_executor(
        **kwargs,
        policy_service=policy_service,
        collection_is_sensitive=collection_is_sensitive,
        llm_provider_factory=metadata.get("llm_provider_factory")
        or getattr(app.state, "workforce_llm_provider_factory", None),
        retrieval_service_factory=metadata.get("retrieval_service_factory")
        or getattr(app.state, "workforce_retrieval_service_factory", None),
        graph_payload_builder=metadata.get("graph_payload_builder")
        or getattr(app.state, "workforce_graph_payload_builder", None),
        checkpoint_store=metadata.get("checkpoint_store")
        or getattr(app.state, "workforce_checkpoint_store", None),
        visual_provider_factory=metadata.get("visual_provider_factory")
        or getattr(app.state, "workforce_visual_provider_factory", None),
        metadata=metadata,
    )


async def _budget_binding_for_request(
    request: Request, config: RAGConfig, tenant_id: str, pool: Any
) -> BudgetSessionBinding | None:
    if not config.rag_budget_enforcer_enabled:
        return None
    user = getattr(request.state, "auth_user", None)
    if user is None or not getattr(user, "session_id", None):
        raise HTTPException(
            status_code=401, detail={"reason": "budget_requires_authenticated_session"}
        )
    if pool is None:
        raise HTTPException(status_code=503, detail={"reason": "budget_persistence_unavailable"})
    try:
        binding = await resolve_budget_session(
            pool,
            config,
            tenant_id=tenant_id,
            subject_id=str(user.user_id),
            auth_session_id=str(user.session_id),
            authenticated_subject_id=str(getattr(user, "email", "") or user.user_id),
        )
    except SessionBudgetError as exc:
        raise HTTPException(status_code=503, detail={"reason": exc.code}) from exc
    request.state.budget_session_id = binding.budget_session_id
    return binding


async def _authorize_workforce_request(
    request: Request, *, require_provider_readiness: bool | None = None
) -> AuthorizedWorkforceContext:
    raw_pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    scoped_pool = _content_pool_for_tenant(raw_pool, tenant_id)
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is None and _header_auth_fallback_enabled(raw_pool):
        subject_id = _subject_from_request(request, fallback="test-subject")
    else:
        if user is None:
            user = await get_current_user(request)
        if user is None:
            raise HTTPException(status_code=401, detail="Not authenticated")
        user = cast(Any, user)
        subject_id = str(user.user_id)
    base_config = await _effective_tenant_config(raw_pool, tenant_id)
    executes_agent_runtime = (
        _request_executes_agent_runtime(request)
        if require_provider_readiness is None
        else require_provider_readiness
    )
    provider_kinds = (
        _agent_runtime_provider_profile_kinds(base_config) if executes_agent_runtime else ()
    )
    effective_config = (
        await _effective_tenant_config(raw_pool, tenant_id, provider_kinds=provider_kinds)
        if provider_kinds
        else base_config
    )
    workflow_pool = await _resolve_workflow_pool(raw_pool, tenant_id, effective_config)
    budget_binding = await _budget_binding_for_request(
        request, effective_config, tenant_id, scoped_pool
    )
    from dashboard.backend.budget_runtime import build_authorized_llm_factory  # noqa: PLC0415

    llm_factory = build_authorized_llm_factory(
        config=effective_config,
        tenant_id=tenant_id,
        subject_id=subject_id,
        pool=scoped_pool,
        budget_binding=budget_binding,
        provider_factory=getattr(app.state, "workforce_llm_provider_factory", None),
    )
    return AuthorizedWorkforceContext(
        config=effective_config,
        tenant_id=tenant_id,
        subject_id=subject_id,
        pool=scoped_pool,
        workflow_pool=workflow_pool,
        collection="general",
        executor_factory=cast(Any, _dashboard_workforce_executor_factory),
        provider_metadata={
            "llm_provider_factory": llm_factory,
            "retrieval_service_factory": getattr(
                app.state, "workforce_retrieval_service_factory", None
            ),
            "graph_payload_builder": getattr(app.state, "workforce_graph_payload_builder", None),
            "checkpoint_store": getattr(app.state, "workforce_checkpoint_store", None),
        },
    )


app.state.workforce_authorize_request = _authorize_workforce_request
app.include_router(
    build_workforce_router(
        _authorize_workforce_request,
        executor_factory=cast(Any, _dashboard_workforce_executor_factory),
    )
)


async def _authorize_agent_tools_request(
    request: Request, collection: str
) -> AuthorizedToolRegistryContext:
    context = await _authorize_workforce_request(request)
    registry = workforce_runtime.build_dashboard_workforce_tool_registry(
        config=context.config,
        tenant_id=context.tenant_id,
        collection=collection,
        pool=context.pool,
        subject_id=context.subject_id,
        policy_service=_policy_service,
    )
    return AuthorizedToolRegistryContext(
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        registry=registry,
        enabled=context.config.rag_agentic_rag_enabled,
    )


app.include_router(build_agent_tools_router(_authorize_agent_tools_request))


async def _authorize_agent_budget_request(request: Request) -> AuthorizedAgentBudgetContext:
    context = await _authorize_workforce_request(request)
    user = getattr(request.state, "auth_user", None)
    return AuthorizedAgentBudgetContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        actor=context.subject_id,
        roles=tuple(getattr(user, "roles", ())),
        is_admin=bool(getattr(user, "is_admin", False)),
        budget_session_id=getattr(request.state, "budget_session_id", None),
    )


app.include_router(build_agent_budget_router(_authorize_agent_budget_request))


async def _authorize_human_review_request(request: Request) -> AuthorizedHumanReviewContext:
    context = await _authorize_workforce_request(request)
    user = getattr(request.state, "auth_user", None)
    roles = tuple(getattr(user, "roles", ()))
    if "owner" in roles:
        roles = (*roles, "reviewer")
    return AuthorizedHumanReviewContext(
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.workflow_pool or context.pool,
        roles=roles,
        is_admin=bool(getattr(user, "is_admin", False)),
    )


app.include_router(build_human_review_router(_authorize_human_review_request))


async def _authorize_governance_request(request: Request) -> AuthorizedGovernanceContext:
    context = await _authorize_workforce_request(request)
    user = getattr(request.state, "auth_user", None)
    return AuthorizedGovernanceContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        roles=tuple(getattr(user, "roles", ())),
        is_admin=bool(getattr(user, "is_admin", False)),
        collection=context.collection,
        policy_service=_policy_service,
        allowed_tenant_ids=(context.tenant_id,),
    )


app.state.governance_authorize_request = _authorize_governance_request
app.include_router(build_governance_router(_authorize_governance_request))


async def _authorize_dual_platform_request(request: Request) -> AuthorizedDualPlatformContext:
    context = await _authorize_workforce_request(request)
    return AuthorizedDualPlatformContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        collection=context.collection,
        executor=getattr(app.state, "dual_platform_executor", None),
        executor_factory=cast(Any, _dashboard_dual_platform_executor_factory),
        metadata=context.provider_metadata,
    )


app.state.dual_platform_authorize_request = _authorize_dual_platform_request
app.include_router(build_dual_platform_router(_authorize_dual_platform_request))


async def _authorize_redaction_request(request: Request) -> AuthorizedRedactionContext:
    raw_pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is None and _header_auth_fallback_enabled(raw_pool):
        subject_id = _subject_from_request(request, fallback="test-subject")
    else:
        if user is None:
            user = await get_current_user(request)
        if user is None:
            raise HTTPException(status_code=401, detail="Not authenticated")
        subject_id = str(getattr(user, "user_id", "") or "").strip()
        if not subject_id:
            raise HTTPException(status_code=401, detail="Not authenticated")
    return AuthorizedRedactionContext(
        tenant_id=tenant_id,
        subject_id=subject_id,
    )


app.state.redaction_authorize_request = _authorize_redaction_request
app.include_router(build_redaction_router(_authorize_redaction_request))
app.openapi_schema = None


async def _authorize_observability_request(request: Request) -> AuthorizedObservabilityContext:
    raw_pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is None and _header_auth_fallback_enabled(raw_pool):
        subject_id = _subject_from_request(request, fallback="test-subject")
        roles: tuple[str, ...] = ()
        is_admin = False
    else:
        if user is None:
            user = await get_current_user(request)
        if user is None:
            raise HTTPException(status_code=401, detail="Not authenticated")
        subject_id = str(getattr(user, "user_id", "") or "").strip()
        if not subject_id:
            raise HTTPException(status_code=401, detail="Not authenticated")
        roles = tuple(getattr(user, "roles", ()))
        is_admin = bool(getattr(user, "is_admin", False))
    return AuthorizedObservabilityContext(
        config=await _effective_tenant_config(raw_pool, tenant_id, provider_kinds=()),
        tenant_id=tenant_id,
        subject_id=subject_id,
        pool=_content_pool_for_tenant(raw_pool, tenant_id),
        roles=roles,
        is_admin=is_admin,
    )


app.state.observability_authorize_request = _authorize_observability_request
app.include_router(build_observability_router(_authorize_observability_request))
app.openapi_schema = None


async def _authorize_vault_governance_request(request: Request) -> AuthorizedVaultGovernanceContext:
    context = await _authorize_observability_request(request)
    return AuthorizedVaultGovernanceContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        roles=context.roles,
        is_admin=context.is_admin,
    )


app.state.vault_governance_authorize_request = _authorize_vault_governance_request
app.include_router(build_vault_governance_router(_authorize_vault_governance_request))


async def _authorize_structured_output_request(
    request: Request,
) -> AuthorizedStructuredOutputContext:
    context = await _authorize_observability_request(request)
    config = await _effective_tenant_config(
        context.pool, context.tenant_id, provider_kinds=("llm",)
    )
    binding = await _budget_binding_for_request(request, config, context.tenant_id, context.pool)
    from dashboard.backend.budget_runtime import build_authorized_llm_factory  # noqa: PLC0415

    factory = build_authorized_llm_factory(
        config=config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        budget_binding=binding,
        provider_factory=getattr(app.state, "structured_output_provider_factory", None),
    )
    return AuthorizedStructuredOutputContext(
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        provider_factory=lambda: factory(config=config, tenant_id=context.tenant_id),
        timeout_seconds=config.rag_runtime_provider_timeout_ms / 1000,
        max_output_tokens=config.rag_budget_llm_max_output_tokens,
    )


app.include_router(build_structured_output_router(_authorize_structured_output_request))


async def _authorize_adversarial_request(request: Request) -> AuthorizedAdversarialContext:
    context = await _authorize_workforce_request(request)
    return AuthorizedAdversarialContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        workflow_pool=context.workflow_pool,
        policy_service=_policy_service,
        executor_factory=build_dashboard_adversarial_executor,
        provider_metadata=context.provider_metadata,
    )


app.include_router(build_adversarial_router(_authorize_adversarial_request))


async def _authorize_web_request(request: Request) -> AuthorizedWebContext:
    context = await _authorize_workforce_request(request)
    return AuthorizedWebContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
    )


app.include_router(build_web_router(_authorize_web_request))


async def _authorize_web_monitoring_request(request: Request) -> AuthorizedWebMonitoringContext:
    context = await _authorize_workforce_request(request)
    return AuthorizedWebMonitoringContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        changedetection_profiles=configured_changedetection_profiles(
            context.config, tenant_id=context.tenant_id
        ),
    )


app.include_router(build_web_monitoring_router(_authorize_web_monitoring_request))


def _orchestration_context_from_workforce(
    context: AuthorizedWorkforceContext, *, collection: str | None = None
) -> AuthorizedOrchestrationContext:
    return AuthorizedOrchestrationContext(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.pool,
        workflow_pool=context.workflow_pool,
        collection=collection or context.collection,
        policy_service=_policy_service,
        provider_metadata=context.provider_metadata,
        provider_factory=(context.provider_metadata or {}).get("llm_provider_factory"),
    )


async def _authorize_orchestration_request(request: Request) -> AuthorizedOrchestrationContext:
    context = await _authorize_workforce_request(request, require_provider_readiness=False)
    return _orchestration_context_from_workforce(context)


async def _prepare_orchestration_execution(
    request: Request, context: AuthorizedOrchestrationContext
) -> AuthorizedOrchestrationContext:
    prepared = await _authorize_workforce_request(request, require_provider_readiness=True)
    prepared_context = _orchestration_context_from_workforce(
        prepared, collection=context.collection
    )
    if (
        prepared_context.tenant_id != context.tenant_id
        or prepared_context.subject_id != context.subject_id
    ):
        raise HTTPException(
            status_code=403,
            detail="Orchestration execution context changed during preparation",
        )
    return prepared_context


app.include_router(
    build_orchestration_router(
        _authorize_orchestration_request,
        prepare_execution=_prepare_orchestration_execution,
    )
)


async def _authorize_workflow_controls_request(
    request: Request,
) -> AuthorizedWorkflowControlContext:
    context = await _authorize_workforce_request(request)
    user = getattr(request.state, "auth_user", None)
    roles = tuple(str(role) for role in getattr(user, "roles", ()) or ())
    from dashboard.backend.workflow_controls_runtime import (  # noqa: PLC0415
        build_dashboard_workflow_control_context,
    )

    return build_dashboard_workflow_control_context(
        config=context.config,
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        pool=context.workflow_pool or context.pool,
        roles=roles,
        is_admin=bool(getattr(user, "is_admin", False)),
    )


app.state.workflows_authorize_request = _authorize_workflow_controls_request
app.include_router(build_workflows_router(_authorize_workflow_controls_request))


async def _authorize_graph_operations_request(request: Request) -> AuthorizedGraphOperationsContext:
    raw_pool = await _resolve_db_pool()
    return await build_graph_operations_context(
        request,
        db_pool=raw_pool,
        authorize_tenant=_authorized_route_tenant,
        effective_config_for_tenant=_effective_tenant_config,
        content_pool_for_tenant=_content_pool_for_tenant,
    )


app.include_router(build_graph_operations_router(_authorize_graph_operations_request))
app.include_router(build_graph_write_queue_router(_authorize_graph_operations_request))


async def _resolve_relation_entity_id(
    conn: Any,
    *,
    tenant_id: str,
    value: Any,
) -> uuid.UUID | None:
    if value in (None, ""):
        return None
    try:
        candidate_id = value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except ValueError:
        candidate_id = None
    if candidate_id is not None:
        row = await conn.fetchrow(
            "SELECT id FROM rag_entities WHERE tenant_id = $1 AND id = $2::uuid",
            tenant_id,
            candidate_id,
        )
        if row is not None:
            raw_id = _row_get(row, "id")
            return raw_id if isinstance(raw_id, uuid.UUID) else uuid.UUID(str(raw_id))
    canonical = str(value).strip().lower()
    if not canonical:
        return None
    row = await conn.fetchrow(
        """
        SELECT id FROM rag_entities
        WHERE tenant_id = $1 AND canonical_name = $2
        ORDER BY created_at ASC
        LIMIT 1
        """,
        tenant_id,
        canonical,
    )
    if row is None:
        return None
    raw_id = _row_get(row, "id")
    if raw_id is None:
        return None
    return raw_id if isinstance(raw_id, uuid.UUID) else uuid.UUID(str(raw_id))


async def _has_candidate_fact_promotion_provenance(
    conn: Any,
    *,
    tenant_id: str,
    fact_id: str,
    document_id: Any,
    evidence_ids: list[Any],
) -> bool:
    try:
        doc_uuid = (
            document_id if isinstance(document_id, uuid.UUID) else uuid.UUID(str(document_id))
        )
    except (TypeError, ValueError):
        return False
    document = await conn.fetchrow(
        "SELECT id FROM rag_documents WHERE tenant_id = $1 AND id = $2::uuid",
        tenant_id,
        doc_uuid,
    )
    if document is None:
        return False
    evidence_text_ids = [str(item) for item in evidence_ids if item]
    evidence_uuid_ids: list[uuid.UUID] = []
    for item in evidence_ids:
        try:
            evidence_uuid_ids.append(item if isinstance(item, uuid.UUID) else uuid.UUID(str(item)))
        except (TypeError, ValueError):
            continue
    if evidence_text_ids or evidence_uuid_ids:
        row = await conn.fetchrow(
            """
            SELECT COUNT(*) AS evidence_count FROM rag_evidence_links
            WHERE tenant_id = $1 AND document_id = $2::uuid
              AND (
                evidence_id = ANY($3::text[])
                OR id = ANY($4::uuid[])
              )
            """,
            tenant_id,
            doc_uuid,
            evidence_text_ids,
            evidence_uuid_ids,
        )
        return int(_row_get(row, "evidence_count", 0) or 0) > 0
    try:
        fact_uuid = uuid.UUID(str(fact_id))
    except ValueError:
        return False
    row = await conn.fetchrow(
        """
        SELECT COUNT(*) AS evidence_count FROM rag_evidence_links
        WHERE tenant_id = $1 AND document_id = $2::uuid
          AND owner_type = 'candidate_fact' AND owner_id = $3::uuid
        """,
        tenant_id,
        doc_uuid,
        fact_uuid,
    )
    return int(_row_get(row, "evidence_count", 0) or 0) > 0


async def _mcp_adapter_factory() -> MCPReadOnlyAdapter:
    claims = None
    try:
        from triple_hybrid_rag import mcp_server as _mcp_server  # noqa: PLC0415

        claims = _mcp_server._CLAIMS.get()  # type: ignore[attr-defined]  # noqa: SLF001
    except Exception:
        claims = None
    pool = _db_pool
    config = _get_runtime_settings()
    if claims is not None and claims.allowed_tenant_ids:
        tenant_id = claims.allowed_tenant_ids[0]
        config = await _effective_tenant_config(pool, tenant_id, provider_kinds=None)
        pool = _content_pool_for_tenant(pool, tenant_id)
    policy_service = _policy_service
    if policy_service is None and pool is not None:
        policy_service = TenantPolicyService(
            config=config, tenant_service=TenantService(pool, config=config)
        )
    return MCPReadOnlyAdapter(config=config, pool=pool, policy_service=policy_service)


async def _resolve_mcp_claims(request: Request) -> MCPSessionClaims:
    user = await get_current_user(request)
    headers = getattr(request, "headers", {}) or {}
    query_params = getattr(request, "query_params", {}) or {}
    selected_tenant = headers.get("X-Tenant-ID") or query_params.get("tenant_id")
    tenant_id = (
        selected_tenant or user.tenant_id or DEFAULT_TENANT_ID
    ).strip() or DEFAULT_TENANT_ID
    raw_pool = _db_pool
    if raw_pool is None or not hasattr(raw_pool, "acquire"):
        raise HTTPException(status_code=503, detail="Database unavailable")
    async with raw_pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT role FROM rag_user_tenant_memberships WHERE user_id = $1::uuid AND tenant_id = $2",
            user.user_id,
            tenant_id,
        )
    if row is None:
        raise HTTPException(status_code=403, detail="Access denied to this tenant")
    role = str(_row_get(row, "role", "member"))
    return MCPSessionClaims(
        subject_id=user.email or user.user_id,
        allowed_tenant_ids=(tenant_id,),
        roles=(role,),
        metadata={"transport": "http", "user_id": user.user_id},
    )


def _mount_mcp_http_transport(config: RAGConfig) -> bool:
    global _mcp_http_mounted
    if _mcp_http_mounted:
        return True
    if not (config.rag_mcp_enabled and config.rag_mcp_http_enabled):
        return False
    if config.rag_mcp_transport != "http":
        return False
    try:
        from triple_hybrid_rag.mcp_server import mount_http  # noqa: PLC0415

        mounted = mount_http(
            app,
            adapter_factory=_mcp_adapter_factory,
            resolve_claims=_resolve_mcp_claims,
            config=config,
        )
    except (ImportError, RuntimeError) as exc:
        message = "MCP HTTP transport requires triple-hybrid-rag[mcp]"
        logger.error("%s: %s", message, exc)
        raise RuntimeError(message) from exc
    if mounted:
        _mcp_http_mounted = True
        logger.info("MCP HTTP transport mounted at %s", config.rag_mcp_http_path)
    return bool(mounted)


async def _authorize_operational_status_tenant(request: Request) -> str:
    raw_pool = await _resolve_db_pool()
    return await _authorized_route_tenant(request, pool=raw_pool)


async def _operational_status_effective_config(request: Request, tenant_id: str) -> RAGConfig:
    del request
    raw_pool = await _resolve_db_pool()
    return await _effective_tenant_config(raw_pool, tenant_id)


def _operational_tls_status(request: Request) -> dict[str, Any]:
    certs_dir = Path(__file__).parent.parent / "certs"
    ssl_keyfile = certs_dir / "key.pem"
    ssl_certfile = certs_dir / "cert.pem"
    return {
        "request_scheme": request.url.scheme,
        "certificate_present": ssl_certfile.exists(),
        "private_key_present": ssl_keyfile.exists(),
    }


def _operational_rate_limiter() -> Any | None:
    return _dashboard_rate_limiter()


def _dashboard_rate_limiter() -> RateLimiter:
    limiter = getattr(app.state, "rate_limiter", None)
    raw_pool = _db_pool.raw_pool if isinstance(_db_pool, TenantScopedPool) else _db_pool
    if (
        raw_pool is not None
        and hasattr(raw_pool, "acquire")
        and not _is_dashboard_test_pool(raw_pool)
    ):
        if (
            not isinstance(limiter, PostgresRateLimiter)
            or getattr(limiter, "_pool", None) is not raw_pool
        ):
            limiter = PostgresRateLimiter(raw_pool)
            app.state.rate_limiter = limiter
        return cast(RateLimiter, limiter)
    if raw_pool is None and not _header_auth_fallback_enabled(raw_pool):
        raise HTTPException(status_code=503, detail={"reason": "rate_limit_unavailable"})
    if limiter is None:
        limiter = RateLimiter()
        app.state.rate_limiter = limiter
    return cast(RateLimiter, limiter)


def _rate_limit_middleware_status() -> dict[str, Any]:
    limiter = getattr(app.state, "rate_limiter", None)
    return {
        "attached": True,
        "durable": isinstance(limiter, PostgresRateLimiter),
        "scope": "tenant_subject_session_endpoint_ip",
    }


async def _rate_limit_authorized_tenant(request: Request) -> str:
    if (
        _db_pool is None
        and not _header_auth_fallback_enabled(_db_pool)
        and not request.headers.get("Authorization")
        and not request.cookies.get("thr_session_id")
    ):
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await _authorized_route_tenant(request, pool=_db_pool)
    except HTTPException as exc:
        if exc.status_code in {401, 403} and not _header_auth_fallback_enabled(_db_pool):
            raise
        if _db_pool is not None and not _is_dashboard_test_pool(_db_pool):
            raise
        if not _header_auth_fallback_enabled(_db_pool):
            raise HTTPException(
                status_code=503, detail={"reason": "rate_limit_unavailable"}
            ) from None
        if _policy_service is None:
            raise
        selected_tenant = request.headers.get("X-Tenant-ID") or request.query_params.get(
            "tenant_id"
        )
        subject = SubjectContext.from_headers(
            subject_id=request.headers.get("X-Subject-ID"),
            allowed_tenants=request.headers.get("X-Subject-Tenants"),
            roles=request.headers.get("X-Subject-Roles"),
            default_tenant_id=getattr(get_settings(), "default_tenant_id", DEFAULT_TENANT_ID),
        )
        try:
            context = await _policy_service.resolve_context(
                requested_tenant_id=selected_tenant,
                subject=subject,
            )
        except TenantPolicyError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"reason": exc.reason, "tenant_id": selected_tenant or DEFAULT_TENANT_ID},
            ) from exc
        return str(context.tenant_id)


def _rate_limit_scope_from_request(request: Request, tenant_id: str) -> RateLimitScope:
    user = getattr(getattr(request, "state", None), "auth_user", None)
    subject_id = (
        getattr(user, "subject_id", None)
        or getattr(user, "user_id", None)
        or request.headers.get("X-Subject-ID")
        or "anonymous"
    )
    session_id = request.cookies.get("thr_session_id") or request.headers.get("X-Session-ID")
    return RateLimitScope(
        tenant_id=tenant_id,
        subject_id=str(subject_id),
        session_id=session_id,
        endpoint=request.url.path,
        action=request.method.upper(),
        ip_address=_request_client_host(request),
    )


def _request_client_host(request: Request) -> str | None:
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    return str(host) if host else None


def _dashboard_docker_runtime_manager() -> Any:
    return get_docker_runtime_manager()


def _trace_steps_from_row(row: Any) -> list[Any]:
    results_json = _row_get(row, "results_json", {})
    if isinstance(results_json, str):
        try:
            results_json = json.loads(results_json)
        except json.JSONDecodeError:
            results_json = {}
    if isinstance(results_json, dict) and isinstance(results_json.get("steps"), list):
        return list(results_json["steps"])
    steps = _row_get(row, "steps", [])
    return steps if isinstance(steps, list) else []


def _trace_metadata_from_row(row: Any) -> dict[str, Any]:
    metadata = _row_get(row, "provider_metadata", _row_get(row, "metadata", {})) or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            metadata = {}
    return metadata if isinstance(metadata, dict) else {}


def _subject_from_request(request: Request, fallback: str = "dashboard-admin") -> str:
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is not None:
        return getattr(user, "email", None) or getattr(user, "user_id", None) or fallback
    if _header_auth_fallback_enabled(_db_pool):
        return request.headers.get("X-Subject-ID") or fallback
    return fallback


def _review_subject_from_request(request: Request) -> str:
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is not None:
        return str(
            getattr(user, "email", None) or getattr(user, "user_id", None) or "dashboard-admin"
        )
    if _header_auth_fallback_enabled(_db_pool):
        subject_id = request.headers.get("X-Subject-ID")
        if subject_id:
            return subject_id
    raise HTTPException(status_code=401, detail={"reason": "subject_required"})


async def _require_admin_role(request: Request) -> None:
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is None and _db_pool is not None:
        user = await get_current_user(request)
        request.state.auth_user = user
    if user is not None:
        if bool(getattr(user, "is_admin", False)):
            return
        raise HTTPException(status_code=403, detail={"reason": "admin_role_required"})
    if _header_auth_fallback_enabled(_db_pool):
        roles = {
            role.strip().lower()
            for role in (request.headers.get("X-Subject-Roles") or "").split(",")
            if role.strip()
        }
        if "admin" in roles:
            return
    raise HTTPException(status_code=403, detail={"reason": "admin_role_required"})


app.include_router(
    build_operational_status_router(
        authorize_tenant=_authorize_operational_status_tenant,
        effective_config=_operational_status_effective_config,
        require_admin=_require_admin_role,
        mcp_mounted=lambda: _mcp_http_mounted,
        tls_status=_operational_tls_status,
        rate_limiter=_operational_rate_limiter,
        rate_limit_middleware_status=_rate_limit_middleware_status,
    )
)
app.include_router(
    build_docker_runtime_router(
        require_admin=_require_admin_role,
        manager_factory=_dashboard_docker_runtime_manager,
    )
)


async def _require_admin_or_owner_role(request: Request, pool: Any | None = None) -> None:
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is None and _db_pool is not None:
        user = await get_current_user(request)
        request.state.auth_user = user
    if user is not None:
        if bool(getattr(user, "is_admin", False)):
            return
        roles = {
            str(role).strip().lower() for role in getattr(user, "roles", []) if str(role).strip()
        }
        if roles.intersection({"admin", "owner"}):
            return
        raise HTTPException(status_code=403, detail={"reason": "admin_or_owner_role_required"})
    if _header_auth_fallback_enabled(pool or _db_pool):
        roles = {
            role.strip().lower()
            for role in (request.headers.get("X-Subject-Roles") or "").split(",")
            if role.strip()
        }
        if roles.intersection({"admin", "owner"}):
            return
    raise HTTPException(status_code=403, detail={"reason": "admin_or_owner_role_required"})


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
        "config_keys": [
            "rag_llm_provider",
            "openai_model",
            "rag_ollama_model",
            "local_vrag_llm_model",
        ],
    },
)

_ADMIN_MODEL_KEYS = frozenset(key for group in _ADMIN_MODEL_GROUPS for key in group["config_keys"])


def _admin_model_groups(
    config: Any, overrides: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    metadata = _build_config_metadata()
    groups: list[dict[str, Any]] = []
    for group in _ADMIN_MODEL_GROUPS:
        values = {key: _config_value(config, key, None, overrides) for key in group["config_keys"]}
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
    payload["set_at"] = _iso_or_none(set_at) or ""
    payload["expires_at"] = _iso_or_none(expires_at)
    return payload


async def _admin_models_response(request: Request, db_pool: Any = None) -> dict[str, Any]:
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    config = get_settings()
    overrides = await _load_runtime_config_overrides(db_pool, tenant_id=tenant_id)
    records = await _get_runtime_config_audit_history(db_pool, tenant_id=tenant_id)
    audit_history = [record for record in (_audit_record_dict(item) for item in records) if record]
    models = [
        model
        for model in _admin_model_groups(config, overrides)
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
    await _require_admin_role(request)
    return await _admin_models_response(request, db_pool)


@app.post("/v1/admin/models/validate")
async def validate_admin_models(request: Request):
    await _require_admin_role(request)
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
    await _require_admin_role(request)
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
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
    if not scoped_updates:
        raise HTTPException(status_code=422, detail={"reason": "empty_model_updates"})
    async with _runtime_config_lock:
        persistence = await _persist_runtime_config_overrides(
            db_pool,
            tenant_id=tenant_id,
            overrides=scoped_updates,
            actor=_subject_from_request(request),
        )
        _require_persisted_runtime_config(persistence)
    response = await _admin_models_response(request, db_pool)
    return {**response, "model_id": model_id, "status": "saved"}


@app.post("/v1/admin/models/reset")
async def reset_admin_models(
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    await _require_admin_role(request)
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    body = await request.json()
    model_ids = body.get("model_ids", []) if isinstance(body, dict) else []
    if not isinstance(model_ids, list):
        raise HTTPException(status_code=422, detail={"reason": "model_ids_must_be_list"})
    reset_keys = _model_keys_for_ids([str(model_id) for model_id in model_ids])
    async with _runtime_config_lock:
        persistence = await _clear_runtime_config_overrides(
            db_pool,
            tenant_id=tenant_id,
            config_keys=reset_keys,
            actor=_subject_from_request(request),
        )
        _require_persisted_runtime_config(persistence)
    response = await _admin_models_response(request, db_pool)
    return {**response, "reset_keys": reset_keys, "status": "reset"}


async def _resolve_db_pool() -> Any:
    override = app.dependency_overrides.get(get_db_pool)
    if override is None:
        override = app.dependency_overrides.get(get_optional_db_pool)
    if override is None:
        if _db_pool is not None:
            return _db_pool
        try:
            database_url = get_settings().database_url
        except Exception:
            return None
        if _is_fixture_database_url(database_url):
            return _DashboardLegacyAsyncpgTestPool(str(database_url))
        return None
    pool = override()
    if hasattr(pool, "__await__"):
        pool = await pool
    return pool


async def _resolve_workflow_pool(raw_pool: Any, tenant_id: str, config: RAGConfig) -> Any:
    resolution = resolve_workflow_database(config)
    if not resolution.separate_database_configured:
        return None
    if _workflow_pool is not None:
        return _content_pool_for_tenant(_workflow_pool, tenant_id)
    if _is_fixture_database_url(resolution.value):
        return _content_pool_for_tenant(
            _DashboardLegacyAsyncpgTestPool(resolution.value), tenant_id
        )
    raise HTTPException(
        status_code=503,
        detail={
            "reason": "workflow_database_unavailable",
            "source": resolution.source,
            "database_url": resolution.redacted_url,
        },
    )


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
    if not request.ingestion.source_type.strip():
        errors.append({"field": "ingestion.sourceType", "message": "Source type is required"})
    if not request.embedding.embed_provider.strip():
        errors.append(
            {"field": "embedding.embedProvider", "message": "Embedding provider is required"}
        )
    if request.retrieval.fusion_method not in {"rrf", "weighted", "adaptive"}:
        errors.append(
            {"field": "retrieval.fusionMethod", "message": "Fusion method is not supported"}
        )
    if request.reranking.rerank_enabled and not request.reranking.rerank_provider.strip():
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
        "rag_parent_chunk_tokens": request.ingestion.chunk_size,
        "rag_chunk_overlap_tokens": request.ingestion.chunk_overlap,
        "rag_embed_provider": request.embedding.embed_provider.strip(),
        "rag_embed_dim_store": request.embedding.embed_dimensions,
        "rag_graph_enabled": request.graph.graph_enabled,
        "rag_entity_extraction_enabled": request.graph.graph_enabled,
        "rag_lexical_weight": request.retrieval.lexical_weight,
        "rag_semantic_weight": request.retrieval.semantic_weight,
        "rag_graph_weight": request.retrieval.graph_weight,
        "rag_lexical_top_k": request.retrieval.top_k,
        "rag_semantic_top_k": request.retrieval.top_k,
        "rag_graph_top_k": request.retrieval.top_k,
        "rag_rerank_top_k": request.retrieval.top_k,
        "rag_final_top_k": request.reranking.max_results,
        "rag_rerank_enabled": request.reranking.rerank_enabled,
        "rag_multistage_rerank_enabled": request.reranking.rerank_enabled,
        "rag_rerank_mmr_lambda": request.reranking.mmr_diversity,
        "rag_diversity_mmr_lambda": request.reranking.mmr_diversity,
    }
    if request.embedding.embed_model.strip():
        overrides["rag_embed_model"] = request.embedding.embed_model.strip()
    if request.graph.graph_enabled and request.graph.entity_extraction_model.strip():
        overrides["rag_ner_model"] = request.graph.entity_extraction_model.strip()
    if request.reranking.rerank_enabled:
        overrides["rag_rerank_provider"] = request.reranking.rerank_provider.strip()
    warnings = [
        "ingestion.sourceType and ingestion.fileTypes are stored as dashboard draft context only; no external source connector was started",
        "retrieval.fusionMethod is accepted as dashboard draft context; runtime fusion implementation is not mutated",
    ]
    return overrides, warnings


@app.post("/v1/pipelines/export")
async def export_dashboard_pipeline(payload: PipelineExportRequest, request: Request):
    tenant_id = await _authorized_route_tenant(request, pool=_db_pool)
    return {**_pipeline_artifact(payload), "tenant_id": tenant_id}


@app.post("/v1/wizard/deploy")
async def deploy_dashboard_wizard(
    payload: WizardDeployRequest,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    await _require_admin_role(request)
    overrides, warnings = _wizard_runtime_overrides(payload)
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    actor = _subject_from_request(request, fallback="dashboard-wizard")
    deployment_payload = {
        "tenant_id": tenant_id,
        "overrides": overrides,
        "source": "dashboard-wizard",
    }
    deployment_id = _stable_dashboard_id("wizard", deployment_payload)
    created_at = _utc_timestamp()
    async with _runtime_config_lock:
        persistence = await _persist_runtime_config_overrides(
            db_pool,
            tenant_id=tenant_id,
            overrides=overrides,
            actor=actor,
        )
        _require_persisted_runtime_config(persistence)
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


_dashboard_query_cache: QueryCache | None = None


def _dashboard_query_cache_for_config(config: RAGConfig) -> QueryCache | None:
    if not bool(getattr(config, "rag_query_cache_enabled", True)):
        return None
    ttl_seconds = int(getattr(config, "rag_query_cache_ttl_seconds", 3600) or 0)
    if ttl_seconds <= 0:
        return None
    global _dashboard_query_cache
    if _dashboard_query_cache is None:
        _dashboard_query_cache = QueryCache(
            CacheConfig(
                enabled=True,
                default_ttl_seconds=ttl_seconds,
            )
        )
    return _dashboard_query_cache


class _CanonicalDashboardRetrievalService:
    def __init__(self, **kwargs: Any) -> None:
        self._service = retrieval_service.CanonicalRetrievalService(**kwargs)

    async def retrieve(self, request: DashboardRetrievalRequest) -> Any:
        return await self._service.retrieve(
            retrieval_service.RetrievalServiceRequest(
                query=request.query,
                tenant_id=request.tenant_id,
                collection=request.collection,
                top_k=request.top_k,
                explain=request.explain,
                subject=request.subject,
            )
        )

    async def close(self) -> None:
        close = getattr(self._service, "close", None)
        if close is not None:
            await close()


def create_retrieval_service(**kwargs: Any) -> Any:
    if "cache" not in kwargs:
        config = kwargs.get("config")
        if not isinstance(config, RAGConfig):
            config = get_settings()
        cache = _dashboard_query_cache_for_config(config)
        if cache is not None:
            kwargs["cache"] = cache
    return _CanonicalDashboardRetrievalService(**kwargs)


def _query_trace_record_id(tenant_id: str, trace_id: str) -> uuid.UUID:
    return uuid.uuid5(
        uuid.NAMESPACE_URL,
        json.dumps(["triple-hybrid-rag:query-trace", tenant_id, trace_id]),
    )


async def _persist_query_trace(db_pool: Any, tenant_id: str, payload: dict[str, Any]) -> None:
    if db_pool is None:
        return
    trace_id = payload.get("trace_id") or f"trace-{uuid.uuid4()}"
    try:
        async with db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO rag_query_traces (
                    trace_id, tenant_id, query_text, results_json, provider_metadata, created_at, id
                )
                VALUES ($1, $2, $3, $4::jsonb, $5::jsonb, $6, $7)
                ON CONFLICT (id) DO NOTHING
                """,
                trace_id,
                tenant_id,
                payload.get("query", ""),
                json.dumps({"steps": payload.get("query_trace", {}).get("steps", [])}),
                json.dumps(
                    {**payload, "history_results_count": int(payload.get("total_results", 0) or 0)}
                ),
                datetime.now(UTC),
                _query_trace_record_id(tenant_id, str(trace_id)),
            )
    except Exception:
        return


def _result_to_contract(result: SearchResult) -> dict[str, Any]:
    return {
        "chunk_id": str(result.chunk_id),
        "occurrence_id": str(result.occurrence_id) if result.occurrence_id else None,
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
        return f"{retrieval.results[0].text.rstrip('.')}."
    return ""


def _has_citable_evidence(citations: Any, evidence: Any) -> bool:
    if isinstance(citations, list) and any(isinstance(item, dict) for item in citations):
        return True
    if isinstance(evidence, dict) and bool(evidence):
        return True
    if isinstance(evidence, list) and bool(evidence):
        return True
    return False


def _bounded_answer_context_pack(
    context_pack: Any,
    *,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Return a prompt-only copy whose text fits the configured context budget."""
    if not isinstance(context_pack, list):
        return []

    bounded = [dict(item) for item in context_pack if isinstance(item, dict)]
    text_indexes = [
        index
        for index, item in enumerate(bounded)
        if isinstance(item.get("text"), str) and item["text"]
    ]
    remaining_chars = max(0, int(max_tokens)) * 4
    if sum(len(str(bounded[index]["text"])) for index in text_indexes) <= remaining_chars:
        return bounded

    for position, index in enumerate(text_indexes):
        remaining_items = len(text_indexes) - position
        item_budget = remaining_chars // remaining_items if remaining_items else 0
        original_text = str(bounded[index]["text"])
        if len(original_text) <= item_budget:
            answer_text = original_text
        else:
            answer_text = original_text[:item_budget].rstrip()
            word_boundary = answer_text.rfind(" ")
            if word_boundary >= item_budget // 2:
                answer_text = answer_text[:word_boundary].rstrip()
        bounded[index]["text"] = answer_text
        remaining_chars = max(0, remaining_chars - len(answer_text))

    return bounded


def _answer_citation_index(citations: Any) -> list[dict[str, Any]]:
    """Keep only the citation-to-evidence mapping needed by answer generation."""
    if not isinstance(citations, list):
        return []

    index: list[dict[str, Any]] = []
    for citation in citations:
        if not isinstance(citation, dict) or not citation.get("label"):
            continue
        evidence_ids: list[str] = []
        chunk_ids: list[str] = []
        evidence_links = citation.get("evidence_links")
        if isinstance(evidence_links, list):
            for link in evidence_links:
                if not isinstance(link, dict):
                    continue
                evidence_id = link.get("evidence_id")
                if evidence_id and str(evidence_id) not in evidence_ids:
                    evidence_ids.append(str(evidence_id))
                chunk_id = link.get("chunk_id")
                if chunk_id and str(chunk_id) not in chunk_ids:
                    chunk_ids.append(str(chunk_id))

        entry: dict[str, Any] = {"label": str(citation["label"])}
        if evidence_ids:
            entry["evidence_ids"] = evidence_ids
        elif chunk_ids:
            entry["chunk_ids"] = chunk_ids
        index.append(entry)
    return index


def _llm_profile_factory_name(provider_type: Any, provider_name: Any) -> str:
    for candidate in (provider_name, provider_type):
        normalized = str(candidate or "").strip().lower().replace("-", "_")
        if normalized in {"openai", "local_vrag", "ollama", "anthropic", "fake"}:
            return normalized
        if normalized == "openai_compatible":
            return "openai"
    return str(provider_name or provider_type or "").strip().lower().replace("-", "_")


async def _active_profile(
    pool: Any, tenant_id: str, provider_kind: str | None = None
) -> dict[str, Any] | None:
    if pool is None:
        return None
    try:
        async with pool.acquire() as conn:
            if provider_kind is None:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND deleted_at IS NULL AND is_active = TRUE
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT 1
                    """,
                    tenant_id,
                )
            else:
                row = await conn.fetchrow(
                    """
                    SELECT * FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND deleted_at IS NULL AND is_active = TRUE
                      AND provider_kind = $2
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT 1
                    """,
                    tenant_id,
                    provider_kind,
                )
        if row is not None:
            return dict(row)
    except Exception as exc:
        logger.warning("Provider profile lookup failed: %s", type(exc).__name__)
        raise HTTPException(503, detail={"reason": "provider_profiles_unavailable"}) from None
    return None


def _profile_is_fresh(profile: dict[str, Any]) -> bool:
    from dashboard.backend.provider_runtime import _profile_is_fresh as profile_is_fresh

    return profile_is_fresh(profile)


async def _generate_answer(
    config: Any,
    request: DashboardRetrievalRequest,
    retrieval: Any,
    db_pool: Any,
    *,
    budget_binding: BudgetSessionBinding | None = None,
    on_token: Callable[[str], Awaitable[None]] | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any], str, str, str]:
    profile = await _active_profile(db_pool, request.tenant_id, provider_kind="llm")
    provider_info: dict[str, Any]
    if profile:
        profile_provider_name = _llm_profile_factory_name(
            profile.get("provider_type"), profile.get("provider_name")
        )
        provider_info = {
            "provider_name": profile_provider_name,
            "model": profile.get("model"),
            "configured": True,
            "provider_type": profile.get("provider_type"),
            "provider_kind": profile.get("provider_kind"),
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
        model_key = {
            "local_vrag": "local_vrag_llm_model",
            "ollama": "rag_ollama_model",
        }.get(str(provider_name), "openai_model")
        provider_info = {
            "provider_name": provider_name,
            "model": _config_value(config, model_key, None),
            "configured": True,
        }

    collection = request.collection or "general"
    if _policy_service is not None:
        tenant_configs = getattr(_policy_service, "tenant_configs", None)
        if tenant_configs is None:
            tenant_configs = getattr(_policy_service, "_tenant_configs", {})
        tenant_policy = tenant_configs.get(request.tenant_id, {})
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
                    "generation_status": "sensitive_external_provider_blocked",
                    "answer_status": "retrieval_only",
                    "policy": {"sensitive": True, "decision": "deny"},
                },
                "retrieval_only",
                "sensitive_external_provider_blocked",
                "not_run",
            )

    synthesized_answer = globals().get("_synthesize_grounded_answer")
    if synthesized_answer is not None:
        generation = await synthesized_answer(
            config=config,
            request=request,
            retrieval=retrieval,
            provider=provider_info,
            db_pool=db_pool,
        )
        verifier = globals().get("_verify_synthesized_answer")
        verification = (
            await verifier(
                answer=generation.get("answer", ""),
                request=request,
                retrieval=retrieval,
                generation=generation,
            )
            if verifier is not None
            else {"status": "verified"}
        )
        return (
            str(generation.get("answer", "")),
            dict(generation.get("provider") or provider_info),
            dict(generation),
            str(generation.get("answer_status", "generated")),
            str(generation.get("generation_status", "succeeded")),
            str(verification.get("status", "verified")),
        )

    import triple_hybrid_rag.providers as providers

    provider: Any = None
    try:
        if profile:
            provider = providers.create_llm_provider_for_profile(
                provider_name=profile_provider_name,
                provider_type=str(profile.get("provider_type") or ""),
                base_url=str(profile.get("base_url") or ""),
                model=str(profile.get("model") or ""),
                api_key="",
                config=config,
                tenant_id=request.tenant_id,
                provider_kind=str(profile.get("provider_kind") or "llm"),
                profile_config=_profile_config(profile.get("config")),
            )
        else:
            provider_name = provider_info.get("provider_name")
            provider = providers.create_llm_provider(
                provider_name=provider_name,
                config=config,
                tenant_id=request.tenant_id,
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
        if budget_binding is not None:
            provider = BudgetedLLMProvider(
                provider,
                budget_binding.service(db_pool, config),
                config,
                tenant_id=request.tenant_id,
                subject_id=budget_binding.subject_id,
                budget_session_id=budget_binding.budget_session_id,
                provider_name=provider_info.get("provider_name"),
                pricing={
                    model: TokenPricing(
                        prompt_per_1k=value.prompt_per_1k,
                        completion_per_1k=value.completion_per_1k,
                    )
                    for model, value in config.rag_budget_model_pricing.items()
                },
            )
        answer_citations = _answer_citation_index(retrieval.metadata.get("citations", []))
        answer_context_pack = _bounded_answer_context_pack(
            retrieval.metadata.get("context_pack", []),
            max_tokens=int(
                _config_value(config, "rag_context_compression_max_tokens", 4096) or 4096
            ),
        )
        context = [
            "Answer using only the supplied context_pack and cite claims with the provided "
            "citation labels.",
        ]
        prompt = json.dumps(
            {
                "query": request.query,
                "context_pack": answer_context_pack,
                "citations": answer_citations,
            }
        )
        timeout = float(_config_value(config, "rag_answer_timeout", 30.0) or 30.0)
        generation_kwargs: dict[str, Any] = {}
        if budget_binding is not None:
            generation_kwargs["max_output_tokens"] = config.rag_budget_llm_max_output_tokens
        streaming = on_token is not None and bool(config.rag_answer_streaming_enabled)
        streaming_mode = (
            "buffered_budget" if streaming and budget_binding is not None else "buffered"
        )
        if streaming and budget_binding is None:
            streaming_mode = "provider"
            stream_generate = getattr(provider, "stream_generate", None)
            if not callable(stream_generate):
                return (
                    "",
                    provider_info,
                    {
                        "ran": False,
                        "reason": "answer_streaming_unavailable",
                        "error": "UnsupportedStreamingProvider",
                        "generation_status": "provider_error",
                        "answer_status": "retrieval_only",
                    },
                    "retrieval_only",
                    "provider_error",
                    "not_run",
                )
            parts: list[str] = []
            async with asyncio.timeout(timeout):
                stream = stream_generate(prompt, tenant_id=request.tenant_id, context=context)
                if inspect.isawaitable(stream):
                    stream = await stream
                try:
                    async for token in stream:
                        if not isinstance(token, str):
                            raise ValueError("invalid_answer_stream_token")
                        if token:
                            parts.append(token)
                            assert on_token is not None
                            await on_token(token)
                finally:
                    close_stream = getattr(stream, "aclose", None)
                    if callable(close_stream):
                        await close_stream()
            answer = "".join(parts)
            if not answer.strip():
                raise ValueError("empty_answer_stream")
        else:
            answer = await asyncio.wait_for(
                provider.generate(
                    prompt, tenant_id=request.tenant_id, context=context, **generation_kwargs
                ),
                timeout=timeout,
            )
        labels = _known_citation_labels(retrieval.metadata.get("citations", []))
        filtered, unknown = _filter_unknown_citations(answer, labels)
        if not filtered.strip() and retrieval.results:
            return (
                _extractive_answer(retrieval),
                provider_info,
                {
                    "ran": True,
                    "reason": "empty_provider_answer",
                    "unknown_citation_labels": unknown,
                    "generation_status": "extractive_fallback",
                    "answer_status": "generated",
                },
                "generated",
                "extractive_fallback",
                "verified",
            )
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
                "streaming_mode": streaming_mode,
            },
            status,
            status if unsupported else "succeeded",
            verification,
        )
    except TimeoutError:
        if on_token is not None and config.rag_answer_streaming_enabled:
            return (
                "",
                provider_info,
                {
                    "ran": True,
                    "reason": "provider_timeout",
                    "error": "TimeoutError",
                    "generation_status": "provider_error",
                    "answer_status": "retrieval_only",
                },
                "retrieval_only",
                "provider_error",
                "not_run",
            )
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
    request: Request | None,
    db_pool: Any | None = None,
    policy_svc: Any | None = None,
    *,
    on_token: Callable[[str], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    pool = db_pool if db_pool is not None else await _resolve_db_pool()
    if request is not None:
        tenant_id = await _authorized_route_tenant(request, request_data.tenant_id, pool=pool)
        user = getattr(request.state, "auth_user", None)
        subject_id = str(getattr(user, "user_id", "") or _subject_from_request(request))
        request_data = replace(
            request_data,
            tenant_id=tenant_id,
            subject=SubjectContext(
                subject_id=subject_id,
                allowed_tenant_ids=(tenant_id,),
                roles=tuple(getattr(user, "roles", ())),
            ),
        )
        pool = _content_pool_for_tenant(pool, tenant_id)
        config = await _effective_tenant_config(pool, tenant_id, provider_kinds=None)
    else:
        config = get_settings()
    service = create_retrieval_service(config=config, pool=pool, policy_service=policy_svc)
    try:
        retrieval = await service.retrieve(request_data)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={"reason": "retrieval_failed", "error": type(exc).__name__},
        ) from exc
    finally:
        if hasattr(service, "close"):
            await service.close()

    metadata = dict(retrieval.metadata or {})
    trace_id = metadata.get("trace_id") or f"trace-{uuid.uuid4()}"
    metadata["trace_id"] = trace_id
    metadata.setdefault("warnings", metadata.get("trace", {}).get("warnings", []))
    citations = metadata.get("citations", []) or []
    generation_kwargs: dict[str, Any] = {}
    if on_token is not None:
        generation_kwargs["on_token"] = on_token
    if request is not None:
        binding = await _budget_binding_for_request(request, config, request_data.tenant_id, pool)
        if binding is not None:
            generation_kwargs["budget_binding"] = binding
            metadata["budget_session_id"] = binding.budget_session_id
    (
        answer,
        provider_info,
        generation,
        answer_status,
        generation_status,
        verification_status,
    ) = await _generate_answer(config, request_data, retrieval, pool, **generation_kwargs)
    if generation_status in {
        "not_run",
        "profile_readiness_not_fresh",
        "provider_error",
        "policy_denied",
    }:
        verification_reason = generation.get("reason")
    else:
        verification_reason = generation.get("reason")
    if generation_status == "not_run":
        metadata.setdefault("warnings", []).append(
            {
                "channel": "answer",
                "stage": "generation",
                "reason": generation.get("reason") or "llm_provider_not_configured",
                "degraded": True,
            }
        )
    citable_evidence = _has_citable_evidence(citations, metadata.get("evidence"))
    if verification_status == "verified" and not citable_evidence:
        verification_status = "not_verified"
        generation["verification_status"] = verification_status
        generation["reason"] = generation.get("reason") or "missing_citable_evidence"
        verification_reason = generation["reason"]
        metadata.setdefault("warnings", []).append(
            {
                "channel": "answer",
                "stage": "verification",
                "reason": "missing_citable_evidence",
                "degraded": True,
            }
        )

    body = {
        "api_version": "v1",
        "query": request_data.query,
        "trace_id": trace_id,
        "answer": answer,
        "answer_status": answer_status,
        "generation_status": generation_status,
        "verification_status": verification_status,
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
        "refusal_status": {
            "refused": generation.get("reason") == "sensitive_external_provider_blocked",
            "reason": generation.get("reason"),
        },
        "channels": metadata.get("trace", {}).get(
            "channel_counts",
            {
                "semantic": len(getattr(retrieval, "semantic_results", [])),
                "lexical": len(getattr(retrieval, "lexical_results", [])),
                "graph": len(getattr(retrieval, "graph_results", [])),
            },
        ),
        "channel_status": metadata.get("channel_status", {}),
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
        db_pool=pool,
        tenant_id=request_data.tenant_id,
        payload={**body, "query_trace": metadata.get("query_trace", {})},
    )
    return body


async def _record_query_history(
    query: str,
    results_count: int,
    *,
    tenant_id: str = "default",
    trace_id: str | None = None,
) -> dict[str, Any]:
    return await get_query_history_store().add(
        tenant_id=tenant_id,
        query_text=query,
        results_count=results_count,
        trace_id=trace_id,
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
                "occurrence_id": result.get("occurrence_id"),
                "parent_id": result.get("parent_id"),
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
        "channel_status": body.get("channel_status", {}),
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
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, query_request.tenant_id, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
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
        query_request.query,
        int(body.get("total_results", 0) or 0),
        tenant_id=tenant_id,
        trace_id=body.get("trace_id"),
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
        "function_version": ANALYTICS_FUNCTION_VERSION,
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


def _raise_invalid_analytics_input(engine: str, message: str) -> NoReturn:
    raise HTTPException(
        status_code=422,
        detail={"reason": f"invalid_{engine.replace('-', '_')}_input", "message": message},
    )


def _analytics_run_payload(record: Any, *, persisted: bool) -> dict[str, Any]:
    return {
        "run_id": record.run_id,
        "function_name": record.function_name,
        "function_version": record.function_version,
        "status": record.status,
        "persisted": persisted,
    }


def _analytics_jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return _analytics_jsonable(value.to_dict())
    if hasattr(value, "items"):
        return {str(key): _analytics_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_analytics_jsonable(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    return value


async def _run_durable_analytics(
    *,
    request: Request,
    db_pool: Any | None,
    engine: str,
    body: BaseModel,
    handler: Callable[[Any], Awaitable[dict[str, Any]]],
    config_handler: Callable[[Any, RAGConfig, str], Awaitable[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    require_persistence = str(request.url.path).startswith("/v1/analytics/")
    if db_pool is None and require_persistence:
        raise HTTPException(
            status_code=503,
            detail={
                "reason": "analytics_persistence_unavailable",
                "message": "The /v1 analytics API requires the durable analytics run store.",
            },
        )

    inputs = {**_analytics_inputs(body), "tenant_id": tenant_id}
    run_id = request.headers.get("X-Analytics-Run-ID") or request.query_params.get("run_id") or None
    effective_config: RAGConfig | None = None

    async def run_handler() -> dict[str, Any]:
        nonlocal effective_config
        if config_handler is None:
            return await handler(body)
        effective_config = await _effective_tenant_config(db_pool, tenant_id, provider_kinds=())
        return await config_handler(body, effective_config, tenant_id)

    if db_pool is None:
        response = await run_handler()
        response["analytics_run"] = {
            "run_id": run_id,
            "function_name": engine,
            "function_version": ANALYTICS_FUNCTION_VERSION,
            "status": "not_persisted",
            "persisted": False,
        }
        return response

    repository = AnalyticsRunRepository(db_pool)
    try:
        started = await repository.start_run(
            tenant_id=tenant_id,
            run_id=run_id,
            function_name=engine,
            function_version=ANALYTICS_FUNCTION_VERSION,
            input_payload=inputs,
            metadata={"api_route": str(request.url.path)},
        )
    except AnalyticsRunConflictError as exc:
        raise HTTPException(
            status_code=409, detail={"reason": "analytics_run_id_conflict", "run_id": run_id}
        ) from exc
    try:
        response = await run_handler()
    except Exception as exc:
        failed = await repository.fail_run(
            tenant_id=tenant_id,
            run_id=started.run_id,
            error=str(exc),
            metadata={"status": ANALYTICS_STATUS_FAILED},
        )
        _ = failed
        raise
    completed = await repository.complete_run(
        tenant_id=tenant_id,
        run_id=started.run_id,
        result_payload=_analytics_jsonable(response),
        metadata={
            "status": ANALYTICS_STATUS_COMPLETED,
            "response_status": str(response.get("status", "")),
            "effective_flags": {
                "rag_brier_calibration_enabled": getattr(
                    effective_config, "rag_brier_calibration_enabled", None
                ),
                "rag_evidence_chain_confidence_enabled": getattr(
                    effective_config, "rag_evidence_chain_confidence_enabled", None
                ),
            }
            if effective_config is not None
            else {},
        },
    )
    response["analytics_run"] = _analytics_run_payload(completed, persisted=True)
    return response


def _parse_causal_query(query: str) -> tuple[str, dict[str, str]]:
    stripped = query.strip()
    if not stripped:
        raise ValueError("query must not be empty")
    if not stripped.startswith("P("):
        return stripped, {}
    if not stripped.endswith(")"):
        raise ValueError("probability query must end with ')'")
    inner = stripped[2:-1].strip()
    if not inner:
        raise ValueError("query variable must not be empty")
    if "|" not in inner:
        return inner.strip(), {}
    variable, raw_evidence = inner.split("|", 1)
    if not variable.strip() or not raw_evidence.strip():
        raise ValueError("conditional query requires a variable and evidence assignments")
    parsed_evidence: dict[str, str] = {}
    for assignment in raw_evidence.split(","):
        if assignment.count("=") != 1:
            raise ValueError("each evidence assignment must use 'variable=state'")
        name, state = assignment.split("=", 1)
        name, state = name.strip(), state.strip()
        if not name or not state:
            raise ValueError("evidence variable and state must not be empty")
        if name in parsed_evidence and parsed_evidence[name] != state:
            raise ValueError("query contains conflicting evidence assignments")
        parsed_evidence[name] = state
    return variable.strip(), parsed_evidence


def _copula_family_for_engine(family: str) -> tuple[str, list[str], bool]:
    normalized = family.strip().lower().replace("-", "_")
    if normalized in {"gaussian", "clayton", "gumbel", "frank", "student_t"}:
        return normalized, [], False
    _raise_invalid_analytics_input("copula", f"unsupported copula family: {family}")


def _run_copula_tail(body: CopulaAnalyticsRequest, tail: str, family: str) -> dict[str, Any]:
    return dict(
        run_copula_analysis(
            body.left_samples,
            body.right_samples,
            family=family,
            tail=tail,
            quantile=body.quantile,
            rolling_window=body.rolling_window,
        ).to_record()
    )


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
        _raise_invalid_analytics_input("causal", "nodes is empty; no Bayesian network to analyze")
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
        _raise_invalid_analytics_input("causal", str(exc))


async def _analytics_centrality(body: CentralityAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.nodes:
        _raise_invalid_analytics_input("centrality", "nodes is empty; no graph to analyze")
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
        _raise_invalid_analytics_input("centrality", str(exc))


async def _analytics_tail_risk(body: TailRiskAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.samples:
        _raise_invalid_analytics_input(
            "tail-risk", "samples is empty; no tail distribution to analyze"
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
        _raise_invalid_analytics_input("tail-risk", str(exc))


async def _analytics_regime(body: RegimeAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.series:
        _raise_invalid_analytics_input("regime", "series is empty; no regime path to decode")
    try:
        result = run_regime_detection(
            body.series,
            stay_probability=body.stay_probability,
        ).to_record()
        return _analytics_response("regime", inputs, result)
    except ValueError as exc:
        _raise_invalid_analytics_input("regime", str(exc))


async def _analytics_info_metrics(body: InformationMetricsAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.observations:
        _raise_invalid_analytics_input(
            "info-metrics", "observations is empty; no empirical distribution to analyze"
        )
    try:
        result = run_information_metrics(
            body.observations,
            paired_observations=body.paired_observations,
            reference_distribution=body.reference_distribution,
        ).to_record()
        return _analytics_response("info-metrics", inputs, result)
    except ValueError as exc:
        _raise_invalid_analytics_input("info-metrics", str(exc))


async def _analytics_time_series(body: TimeSeriesAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.series:
        _raise_invalid_analytics_input("time-series", "series is empty; no VAR model to fit")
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
        _raise_invalid_analytics_input("time-series", str(exc))


async def _analytics_copula(body: CopulaAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.left_samples or not body.right_samples:
        _raise_invalid_analytics_input(
            "copula", "paired samples are empty; no dependence structure to analyze"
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
            degraded = False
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
        _raise_invalid_analytics_input("copula", str(exc))


async def _analytics_game_theory(body: GameTheoryAnalyticsRequest) -> dict[str, Any]:
    inputs = _analytics_inputs(body)
    if not body.payoff_matrix_row or not body.payoff_matrix_col:
        _raise_invalid_analytics_input("game-theory", "payoff matrices are empty; no game to solve")
    try:
        result = run_game_theory(body.payoff_matrix_row, body.payoff_matrix_col).to_record()
        return _analytics_response("game-theory", inputs, result)
    except ValueError as exc:
        _raise_invalid_analytics_input("game-theory", str(exc))


async def _analytics_evidence_chain_confidence(
    body: EvidenceChainConfidenceAnalyticsRequest, config: RAGConfig, tenant_id: str
) -> dict[str, Any]:
    inputs = {**_analytics_inputs(body), "tenant_id": tenant_id}
    if not config.rag_evidence_chain_confidence_enabled:
        raise HTTPException(
            status_code=409,
            detail={
                "reason": "capability_disabled",
                "capability": "evidence_chain_confidence",
                "flag": "rag_evidence_chain_confidence_enabled",
            },
        )
    try:
        from triple_hybrid_rag.graph.evidence_chain import (  # noqa: PLC0415
            EvidenceChainConfig,
            EvidenceHop,
            compute_evidence_chain_confidence,
            evidence_chain,
        )

        chain = evidence_chain(
            tenant_id=tenant_id,
            root_id=body.root_id,
            target_id=body.target_id,
            chain_id=body.chain_id or "",
            metadata=body.metadata,
            hops=(
                EvidenceHop(
                    tenant_id=tenant_id,
                    source_id=hop.source_id,
                    target_id=hop.target_id,
                    relation_type=hop.relation_type,
                    confidence=hop.confidence,
                    evidence_id=hop.evidence_id,
                    sequence=hop.sequence,
                    metadata=hop.metadata,
                )
                for hop in body.hops
            ),
        )
        result = compute_evidence_chain_confidence(
            chain,
            EvidenceChainConfig(
                per_hop_decay=body.per_hop_decay,
                empty_chain_confidence=body.empty_chain_confidence,
            ),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"reason": "invalid_evidence_chain", "message": str(exc)},
        ) from exc
    return _analytics_response(
        "evidence-chain-confidence",
        inputs,
        _analytics_jsonable(result.audit_metadata),
        source="triple_hybrid_rag.graph.evidence_chain",
        warnings=list(result.warnings),
    )


async def _analytics_brier_calibration(
    body: BrierCalibrationAnalyticsRequest, config: RAGConfig, tenant_id: str
) -> dict[str, Any]:
    inputs = {**_analytics_inputs(body), "tenant_id": tenant_id}
    if not config.rag_brier_calibration_enabled:
        raise HTTPException(
            status_code=409,
            detail={
                "reason": "capability_disabled",
                "capability": "brier_calibration",
                "flag": "rag_brier_calibration_enabled",
            },
        )
    try:
        from triple_hybrid_rag.agents.bias_calibration import calibrate_agent_bias  # noqa: PLC0415
        from triple_hybrid_rag.evaluation.brier_calibration import (  # noqa: PLC0415
            BrierCalibration,
        )

        calibration = BrierCalibration(
            guardrail_threshold=body.guardrail_threshold,
            config=config,
        )
        agent_scores = await calibration.compute_brier_score(body.agent_predictions, body.outcomes)
        guardrails = await calibration.check_guardrails(
            agent_scores, threshold=body.guardrail_threshold
        )
        result: dict[str, Any] = {
            "agent_scores": agent_scores,
            "guardrails": guardrails.to_dict(),
            "bias_system": calibrate_agent_bias(
                agent_predictions=body.agent_predictions,
                outcomes=body.outcomes,
                agent_weights=body.agent_weights,
                dimension_weights=body.dimension_weights,
                prediction_dimensions=body.prediction_dimensions,
                prediction_references=body.prediction_references,
                historical_data=body.historical_data if body.include_monthly_evolution else {},
                monthly_outcomes=body.monthly_outcomes,
            ),
        }
        if body.include_correction_multipliers:
            result["correction_multipliers"] = {
                agent_id: record.to_dict()
                for agent_id, record in (
                    await calibration.compute_correction_multipliers(agent_scores)
                ).items()
            }
        else:
            result["correction_multipliers"] = {}
        if body.include_monthly_evolution:
            result["monthly_evolution"] = (
                await calibration.compute_monthly_evolution(
                    body.historical_data, monthly_outcomes=body.monthly_outcomes
                )
            ).to_dict()
        else:
            result["monthly_evolution"] = {}
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"reason": "invalid_brier_calibration_input", "message": str(exc)},
        ) from exc
    return _analytics_response(
        "brier-calibration",
        inputs,
        _analytics_jsonable(result),
        source="triple_hybrid_rag.evaluation.brier_calibration",
    )


def _v1_analytics_payload(response: dict[str, Any], key: str) -> dict[str, Any]:
    return {"api_version": "v1", key: response["result"]}


async def v1_monte_carlo(body: MonteCarloRequest) -> dict[str, Any]:
    return _v1_analytics_payload(await _analytics_monte_carlo(body), "simulation")


async def v1_tail_risk(body: TailRiskRequest) -> dict[str, Any]:
    return _v1_analytics_payload(await _analytics_tail_risk(body), "tail_risk")


async def v1_copula(body: CopulaAnalyticsRequest) -> dict[str, Any]:
    return _v1_analytics_payload(await _analytics_copula(body), "copula")


async def v1_network_centrality(body: NetworkCentralityRequest) -> dict[str, Any]:
    return _v1_analytics_payload(await _analytics_centrality(body), "network")


async def v1_regime_detection(body: RegimeDetectionRequest) -> dict[str, Any]:
    return _v1_analytics_payload(await _analytics_regime(body), "regime")


async def v1_information_metrics(body: InformationTheoryRequest) -> dict[str, Any]:
    return _v1_analytics_payload(await _analytics_info_metrics(body), "info_metrics")


async def v1_time_series(body: TimeSeriesAnalyticsRequest) -> dict[str, Any]:
    return _v1_analytics_payload(await _analytics_time_series(body), "time_series")


async def v1_causal_analytics(body: CausalAnalyticsRequest) -> dict[str, Any]:
    return _v1_analytics_payload(await _analytics_causal(body), "causal")


async def v1_game_theory(body: GameTheoryRequest) -> dict[str, Any]:
    response = await _analytics_game_theory(body)
    if response.get("degraded"):
        reason = str(response.get("result", {}).get("reason") or "invalid game theory request")
        raise HTTPException(
            status_code=400,
            detail={"reason": "invalid_game_theory_request", "message": reason},
        )
    return _v1_analytics_payload(response, "nash")


@app.post("/v1/analytics/monte-carlo")
@app.post("/analytics/monte-carlo")
async def analytics_monte_carlo(
    request: Request,
    body: MonteCarloAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="monte-carlo",
        body=body,
        handler=_analytics_monte_carlo,
    )


@app.post("/v1/analytics/causal")
@app.post("/analytics/causal")
async def analytics_causal(
    request: Request,
    body: CausalAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="causal",
        body=body,
        handler=_analytics_causal,
    )


@app.post("/v1/analytics/centrality")
@app.post("/analytics/centrality")
async def analytics_centrality(
    request: Request,
    body: CentralityAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="centrality",
        body=body,
        handler=_analytics_centrality,
    )


@app.post("/v1/analytics/tail-risk")
@app.post("/analytics/tail-risk")
async def analytics_tail_risk(
    request: Request,
    body: TailRiskAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="tail-risk",
        body=body,
        handler=_analytics_tail_risk,
    )


@app.post("/v1/analytics/regime")
@app.post("/analytics/regime")
async def analytics_regime(
    request: Request,
    body: RegimeAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="regime",
        body=body,
        handler=_analytics_regime,
    )


@app.post("/v1/analytics/info-metrics")
@app.post("/analytics/info-metrics")
async def analytics_info_metrics(
    request: Request,
    body: InformationMetricsAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="info-metrics",
        body=body,
        handler=_analytics_info_metrics,
    )


@app.post("/v1/analytics/time-series")
@app.post("/analytics/time-series")
async def analytics_time_series(
    request: Request,
    body: TimeSeriesAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="time-series",
        body=body,
        handler=_analytics_time_series,
    )


@app.post("/v1/analytics/copula")
@app.post("/analytics/copula")
async def analytics_copula(
    request: Request,
    body: CopulaAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="copula",
        body=body,
        handler=_analytics_copula,
    )


@app.post("/v1/analytics/game-theory")
@app.post("/analytics/game-theory")
async def analytics_game_theory(
    request: Request,
    body: GameTheoryAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="game-theory",
        body=body,
        handler=_analytics_game_theory,
    )


@app.post("/v1/analytics/evidence-chain-confidence")
@app.post("/analytics/evidence-chain-confidence")
async def analytics_evidence_chain_confidence(
    request: Request,
    body: EvidenceChainConfidenceAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="evidence-chain-confidence",
        body=body,
        handler=lambda _body: _analytics_evidence_chain_confidence(
            _body, get_settings(), get_settings().default_tenant_id
        ),
        config_handler=_analytics_evidence_chain_confidence,
    )


@app.post("/v1/analytics/brier-calibration")
@app.post("/analytics/brier-calibration")
async def analytics_brier_calibration(
    request: Request,
    body: BrierCalibrationAnalyticsRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    return await _run_durable_analytics(
        request=request,
        db_pool=db_pool,
        engine="brier-calibration",
        body=body,
        handler=lambda _body: _analytics_brier_calibration(
            _body, get_settings(), get_settings().default_tenant_id
        ),
        config_handler=_analytics_brier_calibration,
    )


@app.get("/v1/analytics/runs")
async def list_analytics_runs(
    request: Request,
    db_pool: Annotated[Any, Depends(get_db_pool)],
    function_name: str | None = Query(default=None, min_length=1, max_length=120),
    limit: int = Query(default=50, ge=1, le=100),
) -> dict[str, Any]:
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    records = await AnalyticsRunRepository(db_pool).list_runs(
        tenant_id=tenant_id, function_name=function_name, limit=limit
    )
    return {
        "tenant_id": tenant_id,
        "runs": [
            {
                **_analytics_run_payload(record, persisted=True),
                "created_at": record.created_at,
                "completed_at": record.completed_at,
                "error": record.error,
            }
            for record in records
        ],
    }


@app.get("/v1/analytics/runs/{run_id}")
async def get_analytics_run(
    run_id: str, request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]
) -> dict[str, Any]:
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    record = await AnalyticsRunRepository(db_pool).get_run(tenant_id=tenant_id, run_id=run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Analytics run not found")
    return {
        "tenant_id": tenant_id,
        "analytics_run": _analytics_run_payload(record, persisted=True),
        "inputs": record.input_payload,
        "response": record.result_payload,
        "metadata": record.metadata,
        "created_at": record.created_at,
        "completed_at": record.completed_at,
        "error": record.error,
    }


def _provider_capabilities() -> dict[str, list[dict[str, Any]]]:
    return {
        "embedding": [
            {"provider_name": "local_vrag", "status": "available", "test_only": False},
            {"provider_name": "jina", "status": "available", "test_only": False},
            {"provider_name": "ollama", "status": "available", "test_only": False},
            {"provider_name": "openai_compatible", "status": "available", "test_only": False},
        ],
        "reranker": [
            {"provider_name": "local_vrag", "status": "available", "test_only": False},
            {"provider_name": "jina", "status": "available", "test_only": False},
        ],
        "llm": [
            {"provider_name": "local_vrag", "status": "available", "test_only": False},
            {"provider_name": "ollama", "status": "available", "test_only": False},
            {"provider_name": "openai", "status": "available", "test_only": False},
            {"provider_name": "openai_compatible", "status": "available", "test_only": False},
        ],
        "vector_store": [{"provider_name": "postgres", "status": "ready", "test_only": False}],
        "lexical_store": [{"provider_name": "postgres", "status": "ready", "test_only": False}],
        "graph_store": [{"provider_name": "postgres", "status": "ready", "test_only": False}],
        "memory_store": [
            {"provider_name": "postgres", "status": "ready", "test_only": False},
            {"provider_name": "zep", "status": "available", "test_only": False},
        ],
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


def _selected_provider(kind: str, config: Any, overrides: dict[str, Any] | None = None) -> str:
    defaults = {
        "embedding": "local_vrag",
        "reranker": "local_vrag",
        "llm": _config_value(config, "rag_llm_provider", "", overrides) or "disabled",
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
    selected = _config_value(config, attr, defaults.get(kind, ""), overrides)
    if selected == "fake":
        return defaults.get(kind, "disabled")
    return selected or defaults.get(kind, "disabled")


def _explicit_provider_config_value(
    config: Any, key: str, overrides: dict[str, Any] | None = None
) -> str | None:
    if overrides and key in overrides:
        value = overrides[key]
    elif key in set(getattr(config, "model_fields_set", set())):
        value = getattr(config, key, None)
    else:
        return None
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _local_vrag_endpoint_field(kind: str) -> str | None:
    return {
        "embedding": "rag_embed_api_base",
        "reranker": "rag_rerank_api_base",
        "ocr": "rag_ocr_api_base",
    }.get(kind)


def _local_vrag_service_endpoint(
    kind: str, config: Any, overrides: dict[str, Any] | None = None
) -> str:
    endpoint_field = _local_vrag_endpoint_field(kind)
    endpoint = (
        _explicit_provider_config_value(config, endpoint_field, overrides)
        if endpoint_field is not None
        else None
    )
    if endpoint is None:
        endpoint = str(
            _config_value(config, "local_vrag_api_base", "https://127.0.0.1:9443", overrides)
        )
    try:
        endpoint = normalize_local_vrag_api_base(endpoint).rstrip("/")
    except ValueError:
        # Keep invalid configuration visible so readiness can reject it.
        return endpoint
    while endpoint.endswith("/v1"):
        endpoint = endpoint[:-3].rstrip("/")
    return endpoint


def _provider_endpoint(
    kind: str, provider_name: str, config: Any, overrides: dict[str, Any] | None = None
) -> str | None:
    if provider_name == "local_vrag":
        if kind == "llm":
            return str(
                _config_value(config, "openai_base_url", "", overrides)
                or _config_value(
                    config, "local_vrag_api_base", "https://127.0.0.1:9443/v1", overrides
                )
            )
        return _local_vrag_service_endpoint(kind, config, overrides)
    if provider_name == "jina":
        return str(_config_value(config, "jina_api_base", "https://api.jina.ai/v1", overrides))
    if provider_name == "ollama":
        return str(
            _config_value(config, "rag_ollama_base_url", "http://127.0.0.1:11434", overrides)
        )
    if provider_name in {"openai", "openai_compatible"}:
        if kind == "embedding":
            return str(_config_value(config, "rag_embed_api_base", "", overrides))
        return str(_config_value(config, "openai_base_url", "https://api.openai.com/v1", overrides))
    if provider_name == "langfuse":
        return str(_config_value(config, "langfuse_host", "", overrides))
    if kind == "memory_store" and provider_name == "zep":
        return str(_config_value(config, "rag_zep_api_url", "", overrides)) or None
    return None


def _provider_model(
    kind: str, provider_name: str, config: Any, overrides: dict[str, Any] | None = None
) -> str | None:
    if provider_name == "local_vrag":
        if kind == "embedding":
            return str(_config_value(config, "rag_embed_model", "", overrides))
        if kind == "reranker":
            return str(_config_value(config, "rag_rerank_model", "", overrides))
        if kind == "ocr":
            return str(_config_value(config, "rag_ocr_model", "", overrides))
        if kind == "llm":
            return str(
                _config_value(config, "local_vrag_llm_model", "", overrides)
                or _config_value(config, "openai_model", "", overrides)
            )
    if provider_name == "jina" and kind == "embedding":
        return str(_config_value(config, "jina_embed_model", "", overrides))
    if provider_name == "ollama" and kind == "embedding":
        return str(_config_value(config, "rag_ollama_embed_model", "", overrides))
    if provider_name == "ollama" and kind == "llm":
        return str(_config_value(config, "rag_ollama_model", "", overrides))
    if provider_name in {"openai", "openai_compatible"} and kind == "embedding":
        return str(_config_value(config, "rag_embed_model", "", overrides))
    if provider_name in {"openai", "openai_compatible"} and kind == "llm":
        return str(_config_value(config, "openai_model", "", overrides))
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


def _sync_readiness_conditions(
    readiness: dict[str, Any], *, default_reason: str = "not_ready"
) -> None:
    status = readiness.get("condition_status")
    if not isinstance(status, dict):
        return
    for condition in readiness.get("conditions", []):
        if not isinstance(condition, dict):
            continue
        name = condition.get("name")
        if name not in status:
            continue
        passed = bool(status[name])
        condition["passed"] = passed
        if passed:
            condition["reason"] = None
        elif name != "Ready" and not condition.get("reason"):
            condition["reason"] = default_reason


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
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    config = get_settings()
    collection = request.query_params.get("collection", "general")
    tenant_overrides = await _load_runtime_config_overrides(db_pool, tenant_id=tenant_id)
    effective_overrides = dict(tenant_overrides)
    if db_pool is None or _is_dashboard_test_pool(db_pool):
        effective_overrides = {**_runtime_config_overrides, **tenant_overrides}
    providers: dict[str, Any] = {}
    for kind, options in _provider_capabilities().items():
        selected = _selected_provider(kind, config, effective_overrides)
        rendered_options = []
        for option in options:
            name = option["provider_name"]
            is_selected = name == selected
            configuration: dict[str, Any] = {"provider": name}
            if kind == "embedding" and name in {"jina", "ollama", "openai_compatible"}:
                api_key_field = {
                    "jina": "jina_api_key",
                    "openai_compatible": "rag_embed_api_key",
                }.get(name)
                if api_key_field:
                    configuration["api_key"] = _redacted(
                        _config_value(config, api_key_field, "", effective_overrides)
                    )
                configuration["endpoint_url"] = _provider_endpoint(
                    kind, name, config, effective_overrides
                )
                configuration["model"] = _provider_model(kind, name, config, effective_overrides)
                configuration["expected_dimensions"] = _config_value(
                    config, "rag_embed_dim_store", None, effective_overrides
                )
            if kind == "observability" and name == "langfuse":
                configuration["api_key"] = _redacted(
                    _config_value(config, "langfuse_secret_key", "", effective_overrides)
                )
                configuration["endpoint_url"] = _provider_endpoint(
                    kind, name, config, effective_overrides
                )
            if kind == "memory_store" and name == "zep":
                configuration["api_key"] = _redacted(
                    _config_value(config, "rag_zep_api_key", "", effective_overrides)
                )
                configuration["endpoint_url"] = _provider_endpoint(
                    kind, name, config, effective_overrides
                )
                configuration["subject_scoped"] = True
                configuration["subject_id"] = _subject_from_request(request, fallback="")
            if kind == "llm" and name in {"ollama", "openai", "openai_compatible"}:
                api_key_field = (
                    "openai_api_key" if name in {"openai", "openai_compatible"} else None
                )
                if api_key_field:
                    configuration["api_key"] = _redacted(
                        _config_value(config, api_key_field, "", effective_overrides)
                    )
                configuration["endpoint_url"] = _provider_endpoint(
                    kind, name, config, effective_overrides
                )
                model = _provider_model(kind, name, config, effective_overrides)
                if model:
                    configuration["model"] = model
            if name == "local_vrag":
                configuration["endpoint_url"] = _provider_endpoint(
                    kind, name, config, effective_overrides
                )
                model = _provider_model(kind, name, config, effective_overrides)
                if model:
                    configuration["model"] = model
            readiness = _readiness_template(False)
            if is_selected:
                if kind == "memory_store" and name == "zep":
                    configured = bool(
                        _config_value(config, "rag_zep_enabled", False, effective_overrides)
                        and _config_value(config, "rag_zep_api_key", "", effective_overrides)
                        and configuration.get("subject_id")
                    )
                    endpoint_safe = _safe_endpoint_for_readiness(
                        name,
                        configuration.get("endpoint_url"),
                        resolve_external_hostname=False,
                    )
                    readiness["condition_status"]["Configured"] = configured
                    readiness["condition_status"]["EndpointSafe"] = endpoint_safe
                    readiness["condition_status"]["ModelCompatible"] = True
                    readiness["condition_status"]["DimensionsCompatible"] = True
                    readiness["conditions"][0]["reason"] = (
                        None if configured else "missing_zep_config_or_subject"
                    )
                    readiness["conditions"][2]["reason"] = (
                        None if endpoint_safe else "unsafe_endpoint"
                    )
                    readiness["warnings"] = []
                    if not configured:
                        readiness["warnings"].append("Configured:missing_zep_config_or_subject")
                    if not endpoint_safe:
                        readiness["warnings"].append("EndpointSafe:unsafe_endpoint")
                if kind == "embedding" and name == "jina":
                    dimensions_ok = (
                        _config_value(config, "rag_embed_dim_store", None, effective_overrides)
                        == 1024
                    )
                    model_ok = bool(_provider_model(kind, name, config, effective_overrides))
                    readiness["condition_status"]["Configured"] = bool(
                        _config_value(config, "jina_api_key", "", effective_overrides)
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
                snapshot_invalidated = "jina_api_key" in effective_overrides or (
                    "jina_embed_model" in effective_overrides
                    and not effective_overrides.get("jina_embed_model")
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
                        "requires_configuration": name in {"jina", "openai", "langfuse", "zep"},
                        "requires_network": name in {"jina", "openai", "langfuse", "zep"},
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


def _provider_configured_for_readiness(
    provider_kind: str,
    provider_name: str,
    config: Any,
    overrides: dict[str, Any],
    *,
    api_key: str | None = None,
    subject_id: str | None = None,
) -> bool:
    if provider_name in {"local_vrag", "ollama", "postgres", "disabled"}:
        return True
    if api_key:
        return True
    if provider_name == "jina":
        return bool(_config_value(config, "jina_api_key", "", overrides))
    if provider_name in {"openai", "openai_compatible"} and provider_kind == "embedding":
        return bool(_config_value(config, "rag_embed_api_key", "", overrides))
    if provider_name in {"openai", "openai_compatible"}:
        return bool(_config_value(config, "openai_api_key", "", overrides))
    if provider_name == "anthropic":
        return False
    if provider_name == "langfuse":
        return bool(_config_value(config, "langfuse_secret_key", "", overrides))
    if provider_kind == "memory_store" and provider_name == "zep":
        return bool(
            _config_value(config, "rag_zep_enabled", False, overrides)
            and _config_value(config, "rag_zep_api_key", "", overrides)
            and subject_id
        )
    return True


def _safe_endpoint_for_readiness(
    provider_name: str,
    endpoint_url: str | None,
    *,
    resolve_external_hostname: bool = True,
) -> bool:
    if provider_name in {"disabled", "postgres"}:
        return True
    if not endpoint_url:
        return True
    parsed = urlparse(endpoint_url)
    host = (parsed.hostname or "").lower()
    allowed_external_hosts = {
        "jina": {"api.jina.ai"},
        "openai": {"api.openai.com"},
        "anthropic": {"api.anthropic.com"},
    }
    if (
        provider_name in allowed_external_hosts
        and host not in allowed_external_hosts[provider_name]
    ):
        return False
    try:
        validate_provider_endpoint_url(
            endpoint_url,
            allow_http=provider_name in {"local_vrag", "ollama"},
            allow_local_loopback=provider_name in {"local_vrag", "ollama"},
            require_local_loopback=provider_name in {"local_vrag", "ollama"},
            resolve_hostname=resolve_external_hostname
            and provider_name not in {"local_vrag", "ollama"},
        )
    except ValueError:
        return False
    return True


def _readiness_probe_urls(
    provider_kind: str, provider_name: str, endpoint_url: str | None
) -> list[str]:
    if not endpoint_url:
        return []
    if provider_name == "local_vrag":
        base = endpoint_url.rstrip("/")
        base_without_v1 = base.removesuffix("/v1")
        return (
            [f"{base_without_v1}/v1/models"]
            if provider_kind != "llm"
            else [f"{base_without_v1}/v1/models", f"{base_without_v1}/models"]
        )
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


def _effective_config_for_readiness(
    config: RAGConfig,
    overrides: dict[str, Any],
    *,
    provider_kind: str,
    provider_name: str,
    endpoint_url: str | None,
) -> RAGConfig:
    update = dict(overrides)
    if provider_name == "local_vrag" and endpoint_url and provider_kind != "llm":
        endpoint_field = _local_vrag_endpoint_field(provider_kind)
        if endpoint_field is not None:
            update[endpoint_field] = endpoint_url
        else:
            update["local_vrag_api_base"] = endpoint_url
    if provider_name == "local_vrag" and endpoint_url and provider_kind == "llm":
        update["openai_base_url"] = endpoint_url
    if not update:
        return config
    return config.model_copy(update=update)


async def _local_vrag_core_health_check(
    provider_kind: str,
    config: RAGConfig,
) -> dict[str, Any] | None:
    checker: Any
    if provider_kind == "embedding":
        checker = LocalVisualRAGEmbedder(config=config)
    elif provider_kind == "reranker":
        checker = LocalVisualRAGReranker(config=config)
    elif provider_kind == "ocr":
        from triple_hybrid_rag.ingestion.ocr import GLMOCR, LightOnOCR, NemotronOCR

        named_backends = (LightOnOCR, NemotronOCR, GLMOCR)
        expected_models = next(
            (
                backend.supported_models
                for backend in named_backends
                if config.rag_ocr_backend == backend.backend_name
                or (
                    config.rag_ocr_backend in {"local_vrag", "auto"}
                    and config.rag_ocr_model in backend.supported_models
                )
            ),
            None,
        )
        if expected_models and config.rag_ocr_model not in expected_models:
            return {"ready": False, "status": "not_ready", "error": "ocr_model_mismatch"}
        checker = (
            LocalVisualRAGOCR(config=config, expected_models=expected_models)
            if expected_models
            else LocalVisualRAGOCR(config=config)
        )
    else:
        return None
    try:
        result = await checker.health_check()
        return dict(result) if isinstance(result, dict) else {"ready": False, "status": "invalid"}
    finally:
        close = getattr(checker, "close", None)
        if close is not None:
            maybe_awaitable = close()
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable


def _apply_core_readiness_probe(
    readiness: dict[str, Any],
    probe: dict[str, Any],
) -> bool:
    readiness["core_health_check"] = _redact_readiness_payload(probe)
    raw_inference = probe.get("inference")
    inference: dict[str, Any] = raw_inference if isinstance(raw_inference, dict) else {}
    ready = bool(probe.get("ready")) and bool(inference.get("ok"))
    readiness["connection_attempted"] = True
    readiness["condition_status"]["Reachable"] = ready
    readiness["condition_status"]["Authenticated"] = ready
    readiness["condition_status"]["ModelCompatible"] = ready
    readiness["conditions"][3]["reason"] = None if ready else "core_health_check_failed"
    readiness["conditions"][4]["reason"] = None if ready else "core_health_check_failed"
    readiness["conditions"][5]["reason"] = None if ready else "inference_probe_failed"
    dimensions = inference.get("dimensions")
    if dimensions is not None:
        readiness["observed_dimensions"] = dimensions
    if not ready:
        error = probe.get("error") or inference.get("reason") or probe.get("status")
        readiness["error"] = str(error or "core_health_check_failed")
    return ready


def _apply_provider_contract_probe(
    readiness: dict[str, Any],
    probe: dict[str, Any],
) -> bool:
    readiness["contract_probe"] = _redact_readiness_payload(probe)
    readiness["connection_attempted"] = True
    ready = bool(probe.get("ready"))
    readiness["condition_status"]["Reachable"] = bool(probe.get("reachable", ready))
    readiness["condition_status"]["Authenticated"] = bool(probe.get("authenticated", ready))
    readiness["condition_status"]["ModelCompatible"] = bool(probe.get("model_compatible", ready))
    if "dimensions_compatible" in probe:
        readiness["condition_status"]["DimensionsCompatible"] = bool(
            probe.get("dimensions_compatible")
        )
    if "observed_dimensions" in probe:
        readiness["observed_dimensions"] = probe["observed_dimensions"]
    reasons = {
        "Reachable": probe.get("reason") or "inference_probe_failed",
        "Authenticated": probe.get("reason") or "invalid_credentials",
        "ModelCompatible": probe.get("reason") or "inference_probe_failed",
        "DimensionsCompatible": probe.get("reason") or "dimension_mismatch",
    }
    for index, condition in enumerate(readiness["conditions"]):
        name = condition.get("name")
        if name not in readiness["condition_status"] or readiness["condition_status"][name]:
            continue
        readiness["conditions"][index]["reason"] = reasons.get(name, "inference_probe_failed")
    if probe.get("error"):
        readiness["error"] = str(probe["error"])
    return ready


def _apply_profile_contract_probe(
    condition_status: dict[str, bool],
    details: dict[str, Any],
    warnings: list[str],
    probe: dict[str, Any],
) -> None:
    details["contract_probe"] = _redact_readiness_payload(probe)
    ready = bool(probe.get("ready"))
    condition_status["Reachable"] = bool(probe.get("reachable", ready))
    condition_status["Authenticated"] = bool(probe.get("authenticated", ready))
    condition_status["ModelCompatible"] = bool(probe.get("model_compatible", ready))
    if "dimensions_compatible" in probe:
        condition_status["DimensionsCompatible"] = bool(probe.get("dimensions_compatible"))
    if "observed_dimensions" in probe:
        details["observed_dimensions"] = probe["observed_dimensions"]
    reason = str(probe.get("reason") or "inference_probe_failed")
    reason_by_condition = {
        "Reachable": reason,
        "Authenticated": reason
        if probe.get("authenticated", True) is False
        else "invalid_credentials",
        "ModelCompatible": reason,
        "DimensionsCompatible": reason if reason == "dimension_mismatch" else "dimension_mismatch",
    }
    reasons = details.setdefault("reasons", {})
    for name in ("Reachable", "Authenticated", "ModelCompatible", "DimensionsCompatible"):
        if name in condition_status and not condition_status[name]:
            condition_reason = reason_by_condition[name]
            reasons.setdefault(name, condition_reason)
            warning = f"{name}:{condition_reason}"
            if warning not in warnings:
                warnings.append(warning)
    if probe.get("error"):
        details["error"] = str(probe["error"])


@app.post("/v1/providers/readiness")
async def v1_providers_readiness(
    request: Request,
    readiness_request: ProviderReadinessRequest,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    config = get_settings()
    scoped_db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    tenant_overrides = await _load_runtime_config_overrides(scoped_db_pool, tenant_id=tenant_id)
    effective_overrides = dict(tenant_overrides)
    if db_pool is None or _is_dashboard_test_pool(db_pool):
        effective_overrides = {**_runtime_config_overrides, **tenant_overrides}
    provider_name = readiness_request.provider_name or _selected_provider(
        readiness_request.provider_kind, config, effective_overrides
    )
    if provider_name not in {"postgres", "disabled"}:
        await _require_admin_or_owner_role(request, db_pool)
    if (
        readiness_request.provider_kind == "ocr"
        and provider_name == "local_vrag"
        and readiness_request.endpoint_url is None
    ):
        config = await _effective_tenant_config(db_pool, tenant_id, provider_kinds=("ocr",))
        effective_overrides = {}
    endpoint_url = readiness_request.endpoint_url
    if endpoint_url is None:
        endpoint_url = _provider_endpoint(
            readiness_request.provider_kind, provider_name, config, effective_overrides
        )
    if provider_name == "local_vrag" and endpoint_url:
        endpoint_url = (
            endpoint_url.removesuffix("/v1")
            if readiness_request.provider_kind != "llm"
            else endpoint_url
        )
    try:
        endpoint_url = _sanitize_endpoint_url_for_storage(endpoint_url)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"reason": "invalid_provider_endpoint", "error": str(exc)},
        ) from exc
    configured = _provider_configured_for_readiness(
        readiness_request.provider_kind,
        provider_name,
        config,
        effective_overrides,
        api_key=readiness_request.api_key,
        subject_id=_subject_from_request(request, fallback=""),
    )
    external_probe_requires_request_key = provider_name in {
        "jina",
        "openai",
        "openai_compatible",
        "anthropic",
        "langfuse",
        "zep",
    }
    has_probe_credentials = (
        bool(readiness_request.api_key) or not external_probe_requires_request_key
    )
    endpoint_safe = _safe_endpoint_for_readiness(
        provider_name,
        endpoint_url,
        resolve_external_hostname=configured and has_probe_credentials,
    )
    dimensions_ok = (
        readiness_request.expected_dimensions is None or readiness_request.expected_dimensions > 0
    )
    ready = configured and endpoint_safe and dimensions_ok and has_probe_credentials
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
        sensitive.get(tenant_id, {}).get("policy", {}).get("sensitive_collections", [])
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
        model = _provider_model(
            readiness_request.provider_kind, provider_name, config, effective_overrides
        )
        if provider_name == "local_vrag" and readiness_request.provider_kind in {
            "embedding",
            "reranker",
            "ocr",
        }:
            effective_config = _effective_config_for_readiness(
                config,
                effective_overrides,
                provider_kind=readiness_request.provider_kind,
                provider_name=provider_name,
                endpoint_url=endpoint_url,
            )
            probe = await _local_vrag_core_health_check(
                readiness_request.provider_kind, effective_config
            )
            ready = _apply_core_readiness_probe(readiness, probe or {})
        else:
            headers = {}
            if readiness_request.api_key:
                if provider_name == "anthropic":
                    headers["x-api-key"] = readiness_request.api_key
                    headers["anthropic-version"] = "2023-06-01"
                else:
                    headers["Authorization"] = f"Bearer {readiness_request.api_key}"
            try:
                verify_tls = should_verify_tls_for_url(endpoint_url or "")
                async with httpx.AsyncClient(timeout=15.0, verify=verify_tls) as client:
                    probe = await probe_provider_readiness(
                        client=client,
                        provider_kind=readiness_request.provider_kind,
                        provider_name=provider_name,
                        endpoint_url=endpoint_url or "",
                        model=model,
                        expected_dimensions=readiness_request.expected_dimensions,
                        headers=headers,
                    )
                    ready = _apply_provider_contract_probe(readiness, probe)
            except httpx.TimeoutException:
                readiness["connection_attempted"] = True
                readiness["condition_status"]["Reachable"] = False
                readiness["conditions"][3]["reason"] = "timeout"
            except Exception as exc:
                readiness["connection_attempted"] = True
                readiness["condition_status"]["Reachable"] = False
                readiness["conditions"][3]["reason"] = exc.__class__.__name__
    readiness["condition_status"]["Ready"] = ready and all(
        value for key, value in readiness["condition_status"].items() if key != "Ready"
    )
    readiness["ready"] = readiness["condition_status"]["Ready"]
    readiness["status"] = "ready" if readiness["ready"] else "not_ready"
    _sync_readiness_conditions(readiness)
    readiness["warnings"] = [
        f"{condition['name']}:{condition['reason']}"
        for condition in readiness["conditions"]
        if condition.get("reason")
    ]
    persistence = {
        "mode": "postgres_provider_readiness",
        "persisted": False,
        "reason": "persistence_unavailable",
    }
    db_pool = scoped_db_pool
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO rag_provider_readiness_snapshots
                        (snapshot_id, tenant_id, provider_kind, provider_name, collection,
                         ready, status, endpoint_url, payload, metadata)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                    """,
                    str(uuid.uuid4()),
                    tenant_id,
                    readiness_request.provider_kind,
                    provider_name,
                    readiness_request.collection or "general",
                    readiness["ready"],
                    readiness["status"],
                    endpoint_url,
                    json.dumps(readiness),
                    json.dumps({}),
                )
            persistence = {
                "mode": "postgres_provider_readiness",
                "persisted": True,
                "reason": None,
            }
        except Exception as exc:
            logger.warning("Provider readiness persistence unavailable: %s", exc)
            persistence = {
                "mode": "postgres_provider_readiness",
                "persisted": False,
                "reason": "persistence_unavailable",
                "error": exc.__class__.__name__,
            }
    readiness["persistence"] = persistence
    return {"api_version": "v1", "readiness": readiness}


@app.get("/v1/database/stats")
async def v1_database_stats(request: Request):
    db_pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                return {
                    "api_version": "v1",
                    "stats": {
                        "documents": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_documents WHERE tenant_id = $1",
                            tenant_id,
                        ),
                        "parent_chunks": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_parent_chunks WHERE tenant_id = $1",
                            tenant_id,
                        ),
                        "child_chunks": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_child_chunks WHERE tenant_id = $1",
                            tenant_id,
                        ),
                        "entities": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_entities WHERE tenant_id = $1",
                            tenant_id,
                        ),
                        "relations": await conn.fetchval(
                            """
                            SELECT COUNT(*)
                            FROM rag_relations
                            WHERE tenant_id = $1
                              AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
                            """,
                            tenant_id,
                        ),
                        "candidate_facts": await conn.fetchval(
                            "SELECT COUNT(*) FROM rag_candidate_facts WHERE tenant_id = $1",
                            tenant_id,
                        ),
                    },
                }
        except Exception:
            pass
    return {"api_version": "v1", "stats": await get_database_stats(request)}


def _workflow_job(row: Any) -> dict[str, Any]:
    metadata = _json_value(_row_get(row, "metadata", {}) or {})
    payload = _json_value(_row_get(row, "payload", {}) or {})
    return {
        "job_id": _row_get(row, "job_id"),
        "tenant_id": _row_get(row, "tenant_id"),
        "workflow_name": _row_get(row, "workflow_name"),
        "status": _row_get(row, "status"),
        "active_step": _row_get(row, "active_step"),
        "completed_steps": _json_value(_row_get(row, "completed_steps", []) or []),
        "file_name": payload.get("file_name"),
        "file_type": payload.get("file_type"),
        "payload": payload,
        "metadata": metadata,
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


async def _persist_v1_ingestion_workflow_job(
    pool: Any | None,
    *,
    tenant_id: str,
    job_id: str,
    workflow_name: str,
    status: str,
    payload: dict[str, Any],
    metadata: dict[str, Any],
    error: str | dict[str, Any] | None = None,
    active_step: str | None = None,
    completed_steps: list[str] | None = None,
) -> None:
    if pool is None:
        raise HTTPException(status_code=503, detail={"reason": "ingestion_job_pool_unavailable"})
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO rag_workflow_jobs (
                job_id, tenant_id, workflow_name, status, active_step, completed_steps,
                payload, metadata, error
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
            ON CONFLICT (tenant_id, job_id) DO UPDATE SET
                workflow_name = EXCLUDED.workflow_name,
                status = EXCLUDED.status,
                active_step = EXCLUDED.active_step,
                completed_steps = EXCLUDED.completed_steps,
                payload = EXCLUDED.payload,
                metadata = EXCLUDED.metadata,
                error = EXCLUDED.error,
                updated_at = now()
            """,
            job_id,
            tenant_id,
            workflow_name,
            status,
            active_step,
            json.dumps(completed_steps or []),
            json.dumps(payload),
            json.dumps(metadata),
            json.dumps(error) if isinstance(error, dict) else error,
        )


async def _v1_ingestion_route_context(
    request: Request, db_pool: Any | None
) -> tuple[str, Any, Any | None, RAGConfig, str]:
    raw_pool = _db_pool if db_pool is not None else await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    scoped_pool = db_pool or _content_pool_for_tenant(raw_pool, tenant_id)
    if scoped_pool is None:
        raise HTTPException(status_code=503, detail={"reason": "content_database_unavailable"})
    effective_config = await _effective_tenant_config(
        raw_pool, tenant_id, provider_kinds=("embedding",)
    )
    subject_id = _subject_from_request(request, fallback="ingestion-api")
    return tenant_id, scoped_pool, raw_pool, effective_config, str(subject_id)


def _feed_ingestion_result_payload(result: Any) -> dict[str, Any]:
    return {
        "source": str(getattr(result, "source", "")),
        "status": str(getattr(result, "status", "")),
        "items_total": int(getattr(result, "items_total", 0) or 0),
        "items_accepted": int(getattr(result, "items_accepted", 0) or 0),
        "items_duplicate": int(getattr(result, "items_duplicate", 0) or 0),
        "items_failed": int(getattr(result, "items_failed", 0) or 0),
        "items_not_ingested": int(getattr(result, "items_not_ingested", 0) or 0),
        "error": getattr(result, "error", None),
        "details": dict(getattr(result, "details", {}) or {}),
    }


def _feed_ingestion_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = {str(result.get("status", "")) for result in results}
    items_failed = sum(int(result.get("items_failed") or 0) for result in results)
    if any(status == "error" for status in statuses) or items_failed > 0:
        status = "failed"
    elif any(status == "success" for status in statuses):
        status = "completed"
    else:
        status = "skipped"
    return {
        "status": status,
        "items_total": sum(int(result.get("items_total") or 0) for result in results),
        "items_accepted": sum(int(result.get("items_accepted") or 0) for result in results),
        "items_duplicate": sum(int(result.get("items_duplicate") or 0) for result in results),
        "items_failed": items_failed,
        "items_not_ingested": sum(int(result.get("items_not_ingested") or 0) for result in results),
        "errors": [
            {"source": result.get("source"), "error": result.get("error")}
            for result in results
            if result.get("error")
        ],
    }


def _validate_feed_source_url(raw_url: str) -> str:
    try:
        return validate_provider_endpoint_url(
            raw_url,
            allow_http=False,
            allow_local_loopback=False,
            resolve_hostname=True,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"reason": "unsafe_feed_url", "message": str(exc)},
        ) from exc


def _feed_sources_requested(body: FeedCoordinatorApiRequest) -> set[str]:
    requested: set[str] = set()
    if body.feed_urls:
        requested.add("rss")
    if body.gdelt_query.strip():
        requested.add("gdelt")
    if body.bluesky_topics:
        requested.add("bluesky")
    if body.markets_query.strip():
        requested.add("markets")
    return requested


def _ensure_feed_ingestion_enabled(config: RAGConfig, body: FeedCoordinatorApiRequest) -> None:
    if not bool(getattr(config, "rag_feed_ingestion_enabled", False)):
        raise HTTPException(status_code=403, detail={"reason": "feed_ingestion_disabled"})
    source_flags = {
        "rss": bool(getattr(config, "feed_rss_enabled", False)),
        "gdelt": bool(getattr(config, "feed_gdelt_enabled", False)),
        "bluesky": bool(getattr(config, "feed_bluesky_enabled", False)),
        "markets": bool(getattr(config, "feed_markets_enabled", False)),
    }
    requested = _feed_sources_requested(body)
    disabled_requested = sorted(source for source in requested if not source_flags[source])
    if disabled_requested:
        raise HTTPException(
            status_code=403,
            detail={"reason": "feed_source_disabled", "sources": disabled_requested},
        )
    if not any(source_flags.values()):
        raise HTTPException(status_code=403, detail={"reason": "feed_sources_disabled"})


def _code_graph_store_factory(pool: Any) -> Any:
    factory = getattr(app.state, "code_graph_store_factory", None)
    if factory is not None:
        return factory(pool)
    from triple_hybrid_rag.code_graph import AsyncPGCodeGraphStore  # noqa: PLC0415

    return AsyncPGCodeGraphStore(pool)


def _code_canonical_ingestion_service_factory(
    *, config: Any, tenant_id: str, collection: str, pool: Any | None
) -> Any:
    factory = getattr(app.state, "code_canonical_ingestion_service_factory", None)
    if factory is not None:
        return factory(config=config, tenant_id=tenant_id, collection=collection, pool=pool)
    service_cls = ingestion_service.CanonicalIngestionService
    return service_cls(
        **_canonical_ingestion_service_kwargs(
            service_cls,
            config=config,
            tenant_id=tenant_id,
            collection=collection,
            pool=pool,
        )
    )


def _feed_coordinator_factory(**kwargs: Any) -> Any:
    factory = getattr(app.state, "feed_coordinator_factory", None)
    if factory is not None:
        return factory(**kwargs)
    from triple_hybrid_rag.ingestion.feed_coordinator import FeedCoordinator  # noqa: PLC0415

    return FeedCoordinator(**kwargs)


async def _write_upload_file_bounded(
    upload: UploadFile, destination: Path, *, max_bytes: int
) -> int:
    written = 0
    with destination.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(status_code=413, detail={"reason": "code_archive_too_large"})
            handle.write(chunk)
    await upload.close()
    if written == 0:
        raise HTTPException(status_code=422, detail={"reason": "code_archive_empty"})
    return written


def _archive_upload_suffix(filename: str) -> str:
    suffixes = "".join(Path(filename or "code.zip").suffixes).lower()
    if suffixes.endswith(
        (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")
    ):
        return suffixes
    raise HTTPException(status_code=422, detail={"reason": "unsupported_code_archive"})


def _extract_validated_code_archive(
    archive_path: Path, destination: Path, *, manifest: Any
) -> list[str]:
    import tarfile
    import zipfile

    from triple_hybrid_rag.code_source_scanner import _safe_archive_member_path  # noqa: PLC0415

    destination_root = destination.resolve()
    allowed_paths = {
        str(file.path)
        for file in manifest.files
        if not str(getattr(file, "parse_status", "")).startswith("skipped_")
    }
    extracted: list[str] = []
    suffixes = "".join(archive_path.suffixes).lower()
    if suffixes.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zip_archive:
            for info in zip_archive.infolist():
                if info.is_dir():
                    continue
                relative_path = _safe_archive_member_path(info.filename)
                if relative_path not in allowed_paths:
                    continue
                target = (destination / relative_path).resolve()
                if destination_root not in {target, *target.parents}:
                    raise ValueError("Uploaded code archive member escapes extraction root")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zip_archive.read(info))
                extracted.append(relative_path)
    else:
        with tarfile.open(archive_path) as tar_archive:
            for member in tar_archive.getmembers():
                if member.isdir():
                    continue
                relative_path = _safe_archive_member_path(member.name)
                if relative_path not in allowed_paths:
                    continue
                extracted_file = tar_archive.extractfile(member)
                if extracted_file is None:
                    raise ValueError("Uploaded code archive member could not be read")
                target = (destination / relative_path).resolve()
                if destination_root not in {target, *target.parents}:
                    raise ValueError("Uploaded code archive member escapes extraction root")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(extracted_file.read())
                extracted.append(relative_path)
    return sorted(extracted)


async def _ingest_code_searchable_content(
    result: Any,
    *,
    tenant_id: str,
    collection: str,
    source_root_id: str,
    pool: Any | None,
    config: Any,
    subject_id: str,
    job_id: str,
) -> dict[str, Any]:
    if not result.file_contents:
        raise ValueError("Uploaded code archive did not contain parseable source content")
    from triple_hybrid_rag.types import SourceKind  # noqa: PLC0415

    service = _code_canonical_ingestion_service_factory(
        config=config, tenant_id=tenant_id, collection=collection, pool=pool
    )
    documents: list[dict[str, Any]] = []
    totals = {
        "documents_processed": 0,
        "parent_chunks": 0,
        "child_chunks": 0,
        "chunks_stored": 0,
    }
    try:
        for relative_path, text in sorted(result.file_contents.items()):
            source_uri = f"code-archive://{source_root_id}/{relative_path}"
            canonical_result = await service.ingest_text(
                text,
                tenant_id=tenant_id,
                collection=collection,
                title=relative_path,
                source_uri=source_uri,
                source_kind=SourceKind.TEXT,
                source_metadata={
                    "ingestion_mode": "code_archive_canonical_ingest_text",
                    "source_root_id": source_root_id,
                    "relative_path": relative_path,
                    "code_graph_namespace": list(result.graph_namespace),
                },
                job_id=f"{job_id}:content:{hashlib.sha256(source_uri.encode()).hexdigest()[:16]}",
                subject_id=subject_id,
            )
            if not getattr(canonical_result, "success", False):
                raise RuntimeError(
                    getattr(canonical_result, "error", None) or "canonical code ingestion failed"
                )
            stats = getattr(canonical_result, "stats", None)
            metadata = dict(getattr(canonical_result, "metadata", {}) or {})
            parent_chunks = int(getattr(stats, "parent_chunks", 0) or 0) if stats else 0
            child_chunks = int(getattr(stats, "child_chunks", 0) or 0) if stats else 0
            chunks_stored = int(getattr(stats, "chunks_stored", 0) or 0) if stats else 0
            documents.append(
                {
                    "source_uri": source_uri,
                    "document_id": str(metadata.get("document_id", "")),
                    "parent_chunks": parent_chunks,
                    "child_chunks": child_chunks,
                    "chunks_stored": chunks_stored,
                }
            )
            totals["documents_processed"] += (
                int(getattr(stats, "documents_processed", 1) or 1) if stats else 1
            )
            totals["parent_chunks"] += parent_chunks
            totals["child_chunks"] += child_chunks
            totals["chunks_stored"] += chunks_stored
    finally:
        close = getattr(service, "close", None)
        if close is not None:
            maybe_awaitable = close()
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
    return {**totals, "documents": documents}


async def _read_upload_file_bounded(upload: UploadFile, *, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(status_code=413, detail={"reason": "code_archive_too_large"})
            chunks.append(chunk)
    finally:
        await upload.close()
    if total == 0:
        raise HTTPException(status_code=422, detail={"reason": "code_archive_empty"})
    return b"".join(chunks)


async def _maybe_close_async(resource: Any) -> None:
    close = getattr(resource, "close", None)
    if close is None:
        return
    maybe_result = close()
    if inspect.isawaitable(maybe_result):
        await maybe_result


def _code_archive_object_storage(config: RAGConfig, *, tenant_id: str) -> Any:
    factory = getattr(app.state, "code_archive_object_storage_factory", None)
    if factory is not None:
        return factory(config=config, tenant_id=tenant_id)
    from triple_hybrid_rag.providers import create_object_storage_provider  # noqa: PLC0415

    return create_object_storage_provider(
        provider_name=str(getattr(config, "rag_object_storage_provider", "local")),
        config=config,
        tenant_id=tenant_id,
        metadata={"root": str(getattr(config, "rag_object_storage_root", "./storage/objects"))},
    )


async def _put_code_archive_object(
    storage: Any,
    content: bytes,
    *,
    tenant_id: str,
    name: str,
) -> dict[str, Any]:
    put_with_result = getattr(storage, "put_object_with_result", None)
    if put_with_result is not None:
        result = await put_with_result(content, tenant_id=tenant_id, name=name)
        return {
            "ref": str(result.ref),
            "checksum": str(result.checksum),
            "size_bytes": int(result.size_bytes),
            "existed": bool(result.existed),
            "metadata": dict(getattr(result, "metadata", {}) or {}),
        }
    ref = await storage.put_object(content, tenant_id=tenant_id, name=name)
    return {
        "ref": str(ref),
        "checksum": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
        "existed": False,
        "metadata": {},
    }


def _code_archive_workflow_definition(*, persist_graph: bool) -> WorkflowDefinition:
    steps = [WorkflowStep("archive_validate")]
    if persist_graph:
        steps.append(WorkflowStep("code_graph_persist"))
    steps.append(WorkflowStep("canonical_text_ingest"))
    return WorkflowDefinition(
        name="code_aware_ingestion",
        steps=tuple(steps),
        description="Durable code archive ingestion from object storage into graph and RAG corpus.",
    )


def _code_archive_workflow_runner(pool: Any, *, persist_graph: bool) -> LocalDBWorkflowRunner:
    factory = getattr(app.state, "code_archive_workflow_runner_factory", None)
    if factory is not None:
        return cast(LocalDBWorkflowRunner, factory(pool=pool, persist_graph=persist_graph))
    return LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(pool),
        definitions=[_code_archive_workflow_definition(persist_graph=persist_graph)],
    )


async def _load_code_archive_result_from_object(
    state: WorkflowJobState,
    *,
    storage: Any,
    effective_config: RAGConfig,
    tenant_id: str,
) -> tuple[Any, Any, dict[str, Any], list[str]]:
    from triple_hybrid_rag.code_source_scanner import (  # noqa: PLC0415
        scan_uploaded_code_archive,
    )
    from triple_hybrid_rag.ingestion.code_aware import (  # noqa: PLC0415
        CodeAwareIngestionRequest,
        CodeAwareIngestor,
        require_code_aware_enabled,
    )

    require_code_aware_enabled(effective_config)
    object_ref = str(state.payload.get("object_ref") or "")
    if not object_ref:
        raise ValueError("Code archive workflow payload is missing object_ref")
    archive_bytes = await storage.get_object(object_ref)
    upload_suffix = str(state.payload.get("upload_suffix") or ".zip")
    source_root = str(state.payload.get("source_root_id") or state.job_id)
    with tempfile.TemporaryDirectory(prefix="thr-code-workflow-") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        upload_path = temp_dir / f"upload{upload_suffix}"
        upload_path.write_bytes(archive_bytes)
        archive_manifest = scan_uploaded_code_archive(
            upload_path, source_root_id=source_root, config=effective_config
        )
        extraction_root = temp_dir / "source"
        extraction_root.mkdir()
        extracted_paths = _extract_validated_code_archive(
            upload_path, extraction_root, manifest=archive_manifest
        )
        scan_config = effective_config.model_copy(
            update={"rag_code_allowed_roots": str(extraction_root)}
        )
        ingestor = CodeAwareIngestor(config=scan_config)
        result = ingestor.ingest_local(
            CodeAwareIngestionRequest(
                source_path=extraction_root,
                tenant_id=tenant_id,
                source_root_id=source_root,
                config=scan_config,
            )
        )
        public_result = result.to_public_dict()
        return ingestor, result, cast(dict[str, Any], public_result), extracted_paths


def _code_archive_state_payload(state: WorkflowJobState) -> dict[str, Any]:
    step_outputs = dict(state.metadata.get("step_outputs", {}) or {})
    validation = dict(step_outputs.get("archive_validate", {}) or {})
    graph = dict(step_outputs.get("code_graph_persist", {}) or {})
    canonical = dict(step_outputs.get("canonical_text_ingest", {}) or {})
    result = validation.get("result") or state.metadata.get("result") or {}
    searchable = (
        canonical.get("searchable_content") or state.metadata.get("searchable_content") or {}
    )
    errors: list[dict[str, Any]] = []
    if state.error:
        errors.append({"type": "WorkflowError", "message": state.error})
    persisted_graph = (
        bool(graph.get("persisted_graph")) or "code_graph_persist" in state.completed_steps
    )
    if not bool(state.payload.get("persist_graph", True)):
        persisted_graph = False
    persisted_searchable = bool(searchable) and "canonical_text_ingest" in state.completed_steps
    return {
        "api_version": "v1",
        "job": {
            "job_id": state.job_id,
            "tenant_id": state.tenant_id,
            "workflow_name": state.workflow_name,
            "status": state.status,
            "active_step": state.active_step,
            "completed_steps": list(state.completed_steps),
        },
        "result": result,
        "searchable_content": searchable,
        "state": {
            "persisted_graph": persisted_graph,
            "persisted_searchable_content": persisted_searchable,
            "extracted_files": int(validation.get("extracted_files", 0) or 0),
            "object_ref": state.payload.get("object_ref"),
            "object_checksum": state.payload.get("object_checksum"),
            "errors": errors,
        },
    }


def _code_archive_failure_detail(state: WorkflowJobState, *, reason: str) -> dict[str, Any]:
    payload = _code_archive_state_payload(state)
    return {"reason": reason, **payload}


async def _run_code_archive_ingestion(
    *,
    file: UploadFile | None,
    request: Request,
    db_pool: Any | None,
    source_root_id: str | None,
    collection: str,
    persist_graph: bool,
    job_id: str | None = None,
) -> dict[str, Any]:
    (
        tenant_id,
        scoped_pool,
        _raw_pool,
        effective_config,
        subject_id,
    ) = await _v1_ingestion_route_context(request, db_pool)
    from triple_hybrid_rag.ingestion.code_aware import require_code_aware_enabled  # noqa: PLC0415

    requested_job_id = job_id.strip() if job_id else None
    if requested_job_id is not None and not re.fullmatch(
        r"[A-Za-z0-9_.:-]{1,160}", requested_job_id
    ):
        raise HTTPException(status_code=422, detail={"reason": "invalid_job_id"})
    storage = _code_archive_object_storage(effective_config, tenant_id=tenant_id)
    runner = _code_archive_workflow_runner(scoped_pool, persist_graph=persist_graph)
    try:
        existing_state = (
            await runner.get_status(requested_job_id, tenant_id=tenant_id)
            if requested_job_id
            else None
        )
        if existing_state is not None and existing_state.payload.get("object_ref"):
            payload = dict(existing_state.payload)
            if file is not None:
                await file.close()
            source_root = str(payload.get("source_root_id") or source_root_id or requested_job_id)
            active_job_id = existing_state.job_id
        else:
            if file is None:
                raise HTTPException(
                    status_code=400, detail={"reason": "code_archive_file_required"}
                )
            require_code_aware_enabled(effective_config)
            active_job_id = requested_job_id or f"code-aware-{uuid.uuid4()}"
            safe_filename = Path(file.filename or "code.zip").name
            upload_suffix = _archive_upload_suffix(safe_filename)
            max_bytes = int(getattr(effective_config, "rag_code_max_archive_uncompressed_bytes", 1))
            archive_bytes = await _read_upload_file_bounded(file, max_bytes=max_bytes)
            object_result = await _put_code_archive_object(
                storage,
                archive_bytes,
                tenant_id=tenant_id,
                name=safe_filename,
            )
            source_root = source_root_id or f"code-upload:{object_result['checksum'][:16]}"
            payload = {
                "file_name": safe_filename,
                "file_type": upload_suffix.lstrip("."),
                "upload_suffix": upload_suffix,
                "source_root_id": source_root,
                "collection": collection,
                "persist_graph": persist_graph,
                "subject_id": subject_id,
                "object_ref": object_result["ref"],
                "object_checksum": object_result["checksum"],
                "object_size_bytes": object_result["size_bytes"],
                "object_existed": object_result["existed"],
            }
            idempotency_key = (
                "code_archive:"
                f"{tenant_id}:{object_result['checksum']}:{source_root}:{collection}:{persist_graph}"
            )
            try:
                submitted = await runner.submit_workflow(
                    "code_aware_ingestion",
                    payload,
                    tenant_id=tenant_id,
                    job_id=active_job_id,
                    metadata={"progress": 0.0, "queued_at": datetime.now(UTC).isoformat()},
                    idempotency_key=idempotency_key,
                )
            except WorkflowConflictError as exc:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "reason": exc.reason,
                        "job_id": exc.job_id,
                        "workflow_name": exc.existing_workflow_name,
                    },
                ) from exc
            if submitted.payload.get("object_checksum") not in {None, object_result["checksum"]}:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "reason": "code_archive_job_payload_conflict",
                        "job_id": submitted.job_id,
                    },
                )
            active_job_id = submitted.job_id
            payload = dict(submitted.payload)

        async def archive_validate_handler(state: WorkflowJobState, _step: str) -> dict[str, Any]:
            (
                _ingestor,
                _result,
                public_result,
                extracted_paths,
            ) = await _load_code_archive_result_from_object(
                state,
                storage=storage,
                effective_config=effective_config,
                tenant_id=tenant_id,
            )
            return {
                "result": public_result,
                "extracted_files": len(extracted_paths),
                "source_root_id": source_root,
            }

        async def graph_persist_handler(state: WorkflowJobState, _step: str) -> dict[str, Any]:
            (
                _ingestor,
                result,
                public_result,
                _extracted_paths,
            ) = await _load_code_archive_result_from_object(
                state,
                storage=storage,
                effective_config=effective_config,
                tenant_id=tenant_id,
            )
            if bool(state.payload.get("persist_graph", True)):
                graph_store = _code_graph_store_factory(scoped_pool)
                await graph_store.persist(result.graph_records)
                await _maybe_close_async(graph_store)
                persisted = True
            else:
                persisted = False
            return {"persisted_graph": persisted, "result": public_result}

        async def canonical_text_handler(state: WorkflowJobState, _step: str) -> dict[str, Any]:
            (
                ingestor,
                result,
                _public_result,
                _extracted_paths,
            ) = await _load_code_archive_result_from_object(
                state,
                storage=storage,
                effective_config=effective_config,
                tenant_id=tenant_id,
            )
            persistence = await ingestor.persist_result(
                result,
                pool=scoped_pool,
                tenant_id=tenant_id,
                collection=str(state.payload.get("collection") or collection),
                source_root_id=str(state.payload.get("source_root_id") or source_root),
                subject_id=str(state.payload.get("subject_id") or subject_id),
                job_id=f"{state.job_id}:content",
                persist_graph=False,
                graph_store=None,
                canonical_service_factory=_code_canonical_ingestion_service_factory,
                config=effective_config,
            )
            searchable = persistence.to_public_dict()
            return {"searchable_content": searchable}

        handlers = {
            "archive_validate": archive_validate_handler,
            "canonical_text_ingest": canonical_text_handler,
        }
        if persist_graph:
            handlers["code_graph_persist"] = graph_persist_handler
        try:
            result = await runner.run_workflow(
                "code_aware_ingestion",
                payload,
                tenant_id=tenant_id,
                job_id=active_job_id,
                metadata={"progress": 0.0},
                handlers=handlers,
                resume=True,
                idempotency_key=None,
            )
        except WorkflowConflictError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "reason": exc.reason,
                    "job_id": exc.job_id,
                    "workflow_name": exc.existing_workflow_name,
                },
            ) from exc
        response_payload = _code_archive_state_payload(result.state)
        if result.success:
            return response_payload
        if result.state.status == "running":
            raise HTTPException(
                status_code=409,
                detail=_code_archive_failure_detail(
                    result.state, reason="code_archive_job_running"
                ),
            )
        error_text = result.error or ""
        if "requires RAG_CODE_INGESTION_ENABLED" in error_text:
            status_code = 403
        elif "archive" in error_text.lower() or "repository-relative" in error_text.lower():
            status_code = 422
        else:
            status_code = 503
        raise HTTPException(
            status_code=status_code,
            detail=_code_archive_failure_detail(
                result.state,
                reason="code_aware_ingestion_failed",
            ),
        )
    except HTTPException:
        raise
    except ValueError as exc:
        active_job_id = (
            requested_job_id or locals().get("active_job_id") or f"code-aware-{uuid.uuid4()}"
        )
        error = {"type": type(exc).__name__, "message": str(exc)}
        await _persist_v1_ingestion_workflow_job(
            scoped_pool,
            tenant_id=tenant_id,
            job_id=str(active_job_id),
            workflow_name="code_aware_ingestion",
            status="failed",
            payload={
                "collection": collection,
                "source_root_id": source_root_id,
                "persist_graph": persist_graph,
            },
            metadata={
                "progress": 1.0,
                "state": {
                    "persisted_graph": False,
                    "persisted_searchable_content": False,
                    "errors": [error],
                },
            },
            error=error,
        )
        status_code = 403 if "requires RAG_CODE_INGESTION_ENABLED" in str(exc) else 422
        raise HTTPException(
            status_code=status_code,
            detail={
                "reason": "code_aware_ingestion_failed",
                "job_id": str(active_job_id),
                "error": error,
            },
        ) from exc
    except Exception as exc:
        logger.exception("Code archive ingestion failed")
        active_job_id = (
            requested_job_id or locals().get("active_job_id") or f"code-aware-{uuid.uuid4()}"
        )
        error = {
            "type": type(exc).__name__,
            "message": "Code archive ingestion failed; server logs contain diagnostic details.",
        }
        await _persist_v1_ingestion_workflow_job(
            scoped_pool,
            tenant_id=tenant_id,
            job_id=str(active_job_id),
            workflow_name="code_aware_ingestion",
            status="failed",
            payload={
                "collection": collection,
                "source_root_id": source_root_id,
                "persist_graph": persist_graph,
            },
            metadata={
                "progress": 1.0,
                "state": {
                    "persisted_graph": False,
                    "persisted_searchable_content": False,
                    "errors": [error],
                },
            },
            error=error,
        )
        raise HTTPException(
            status_code=503,
            detail={"reason": "code_aware_ingestion_unavailable", "job_id": str(active_job_id)},
        ) from exc
    finally:
        await _maybe_close_async(storage)


@app.post("/v1/ingestion/code", status_code=201)
@app.post("/v1/ingestion/code-aware", status_code=201, include_in_schema=False)
async def v1_code_archive_ingestion(
    request: Request,
    file: Annotated[UploadFile | None, File()] = None,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)] = None,
    source_root_id: Annotated[str | None, Form()] = None,
    collection: Annotated[str, Form(min_length=1, max_length=120)] = "code",
    persist_graph: Annotated[bool, Form()] = True,
    job_id: Annotated[str | None, Form()] = None,
) -> dict[str, Any]:
    return await _run_code_archive_ingestion(
        file=file,
        request=request,
        db_pool=db_pool,
        source_root_id=source_root_id,
        collection=collection,
        persist_graph=persist_graph,
        job_id=job_id,
    )


@app.get("/v1/ingestion/capabilities")
@app.get("/capabilities")
async def app_capabilities(
    request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
) -> dict[str, Any]:
    raw_pool = _db_pool if db_pool is not None else await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    effective_config = await _effective_tenant_config(raw_pool, tenant_id)
    feed_sources = {
        "rss": bool(getattr(effective_config, "feed_rss_enabled", False)),
        "gdelt": bool(getattr(effective_config, "feed_gdelt_enabled", False)),
        "bluesky": bool(getattr(effective_config, "feed_bluesky_enabled", False)),
        "markets": bool(getattr(effective_config, "feed_markets_enabled", False)),
    }
    return {
        "api_version": "v1",
        "tenant_id": tenant_id,
        "capabilities": {
            "code_ingestion": {
                "enabled": bool(getattr(effective_config, "rag_code_ingestion_enabled", False))
                and str(getattr(effective_config, "rag_code_ingestion_mode", "")).lower() == "code",
                "mode": str(getattr(effective_config, "rag_code_ingestion_mode", "disabled")),
                "upload_archive": True,
                "server_source_path": False,
                "endpoint": "/v1/ingestion/code",
            },
            "feed_ingestion": {
                "enabled": bool(getattr(effective_config, "rag_feed_ingestion_enabled", False)),
                "sources": feed_sources,
                "endpoint": "/v1/ingestion/feeds",
            },
        },
    }


@app.post("/v1/ingestion/feeds", status_code=201)
@app.post("/v1/ingestion/feeds/poll", status_code=201)
async def v1_feed_coordinator_poll(
    body: FeedCoordinatorApiRequest,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
) -> dict[str, Any]:
    (
        tenant_id,
        scoped_pool,
        _raw_pool,
        effective_config,
        subject_id,
    ) = await _v1_ingestion_route_context(request, db_pool)
    _ensure_feed_ingestion_enabled(effective_config, body)
    feed_urls = [_validate_feed_source_url(url) for url in body.feed_urls]
    job_id = f"feed-coordinator-{uuid.uuid4()}"
    payload = {
        "feed_urls": feed_urls,
        "gdelt_query": body.gdelt_query,
        "bluesky_topics": body.bluesky_topics,
        "markets_query": body.markets_query,
        "markets_source": body.markets_source,
        "markets_limit": body.markets_limit,
        "collection": body.collection,
        "subject_id": subject_id,
    }
    coordinator: Any | None = None
    try:
        coordinator = _feed_coordinator_factory(
            config=effective_config,
            feed_urls=feed_urls,
            gdelt_query=body.gdelt_query,
            bluesky_topics=tuple(body.bluesky_topics),
            markets_query=body.markets_query,
            markets_source=body.markets_source,
            markets_limit=body.markets_limit,
            tenant_id=tenant_id,
            pool=scoped_pool,
            collection=body.collection,
        )
        raw_results = await coordinator.ingest_all()
        results = [_feed_ingestion_result_payload(result) for result in raw_results]
        summary = _feed_ingestion_summary(results)
        status = str(summary["status"])
        await _persist_v1_ingestion_workflow_job(
            scoped_pool,
            tenant_id=tenant_id,
            job_id=job_id,
            workflow_name="feed_coordinator",
            status=status,
            payload=payload,
            metadata={"progress": 1.0, "result": {"summary": summary, "sources": results}},
            error=summary["errors"] if summary["errors"] else None,
            completed_steps=[
                result["source"] for result in results if result["status"] == "success"
            ],
        )
        return {
            "api_version": "v1",
            "job": {
                "job_id": job_id,
                "tenant_id": tenant_id,
                "workflow_name": "feed_coordinator",
                "status": status,
            },
            "summary": summary,
            "sources": results,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Feed coordinator ingestion failed")
        error = {
            "type": type(exc).__name__,
            "message": "Feed ingestion failed; server logs contain diagnostic details.",
        }
        await _persist_v1_ingestion_workflow_job(
            scoped_pool,
            tenant_id=tenant_id,
            job_id=job_id,
            workflow_name="feed_coordinator",
            status="failed",
            payload=payload,
            metadata={"progress": 1.0, "result": {"summary": None, "sources": []}},
            error=error,
        )
        raise HTTPException(
            status_code=503, detail={"reason": "feed_coordinator_unavailable", "job_id": job_id}
        ) from exc
    finally:
        if coordinator is not None:
            close = getattr(coordinator, "close", None)
            if close is not None:
                maybe_awaitable = close()
                if inspect.isawaitable(maybe_awaitable):
                    await maybe_awaitable


@app.get("/v1/ingestion/jobs")
async def v1_ingestion_jobs(
    request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
):
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="ingestion_jobs_unavailable")
    try:
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM rag_workflow_jobs WHERE tenant_id = $1 ORDER BY created_at DESC",
                tenant_id,
            )
    except HTTPException:
        raise
    except Exception:
        logger.warning("Ingestion jobs listing unavailable")
        raise HTTPException(status_code=503, detail="ingestion_jobs_unavailable") from None
    return {"api_version": "v1", "jobs": [_workflow_job(row) for row in rows]}


@app.get("/v1/ingestion/jobs/{job_id}")
async def v1_ingestion_job(
    job_id: str, request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
):
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="ingestion_jobs_unavailable")
    try:
        async with db_pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM rag_workflow_jobs WHERE tenant_id = $1 AND job_id = $2",
                tenant_id,
                job_id,
            )
    except HTTPException:
        raise
    except Exception:
        logger.warning("Ingestion job detail unavailable")
        raise HTTPException(status_code=503, detail="ingestion_jobs_unavailable") from None
    if row is None:
        raise HTTPException(status_code=404, detail="Ingestion job not found")
    return {"api_version": "v1", "job": _workflow_job(row)}


@app.get("/v1/documents")
async def v1_documents(request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]):
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    try:
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT d.id, d.tenant_id, d.file_name, d.collection, d.title,
                       d.ingestion_status, d.created_at,
                       (
                           SELECT COUNT(*) FROM rag_chunk_occurrences o
                           WHERE o.document_id = d.id AND o.tenant_id = d.tenant_id
                       ) + (
                           SELECT COUNT(*) FROM rag_child_chunks c
                           WHERE c.document_id = d.id AND c.tenant_id = d.tenant_id
                             AND NOT EXISTS (
                                 SELECT 1 FROM rag_chunk_occurrences o
                                 WHERE o.tenant_id = c.tenant_id AND o.document_id = d.id
                                   AND o.chunk_id = c.id
                             )
                       ) as chunk_count
                FROM rag_documents d
                WHERE d.tenant_id = $1
                ORDER BY d.created_at DESC
                """,
                tenant_id,
            )
    except Exception:
        logger.warning("Tenant document listing failed")
        raise HTTPException(status_code=503, detail="Document listing unavailable") from None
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
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    effective_config = await _effective_tenant_config(db_pool, tenant_id)
    try:
        return await graph_runtime.build_dashboard_graph_payload(
            config=effective_config,
            tenant_id=tenant_id,
            pool=db_pool,
            filters=graph_runtime.dashboard_graph_filters_from_query(request.query_params),
            graph_store_factory=graph_runtime.create_graph_store,
            graph_store_metadata={},
        )
    except graph_runtime.GraphDashboardRuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail={"reason": "graph_provider_unavailable", "message": str(exc)},
        ) from exc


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


async def _obsidian_document_ids_by_path(
    db_pool: Any,
    *,
    tenant_id: str,
    vault_id: str,
    source_hashes_by_path: Mapping[str, str],
) -> dict[str, uuid.UUID]:
    if not source_hashes_by_path:
        return {}
    async with TenantScopedPool(db_pool, tenant_id).acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id::text AS id,
                   metadata #>> '{obsidian,note_path}' AS note_path,
                   metadata #>> '{obsidian,source_hash}' AS source_hash
            FROM rag_documents
            WHERE tenant_id = $1
              AND metadata #>> '{obsidian,vault_id}' = $2
              AND metadata #>> '{obsidian,sync_schema_version}' = $3
              AND metadata #>> '{obsidian,note_path}' = ANY($4::text[])
              AND COALESCE(metadata #>> '{obsidian,stale}', 'false') != 'true'
            ORDER BY metadata #>> '{obsidian,note_path}',
                     metadata #>> '{obsidian,source_hash}',
                     id
            """,
            tenant_id,
            vault_id,
            "obsidian-sync/v1",
            sorted(source_hashes_by_path),
        )
    rows_by_path: dict[str, list[Any]] = {}
    for row in rows:
        note_path = str(_row_get(row, "note_path") or "")
        if not note_path:
            continue
        rows_by_path.setdefault(note_path, []).append(row)
    document_ids: dict[str, uuid.UUID] = {}
    for note_path, expected_source_hash in source_hashes_by_path.items():
        candidates = rows_by_path.get(note_path, [])
        if not candidates:
            continue
        exact_matches = [
            row
            for row in candidates
            if str(_row_get(row, "source_hash") or "") == expected_source_hash
        ]
        if len(exact_matches) == 1:
            document_ids[note_path] = uuid.UUID(str(exact_matches[0]["id"]))
            continue
        if len(exact_matches) > 1:
            raise ValueError(f"Ambiguous active Obsidian documents for {note_path}")
        raise ValueError(f"Unproven active Obsidian document source hash for {note_path}")
    return document_ids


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
        db_pool = await _resolve_db_pool()
        config = await _effective_tenant_config(db_pool, tenant_id)
        scoped_pool = TenantScopedPool(db_pool, tenant_id)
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
        source_hashes_by_path = {
            str(note.path): str(
                (note.parsed.metadata.get("obsidian", {}) or {}).get("source_hash") or ""
            )
            for note in sync_notes
            if isinstance(note.parsed.metadata.get("obsidian", {}), dict)
            and (note.parsed.metadata.get("obsidian", {}) or {}).get("source_hash")
        }

        sync_request = ObsidianSyncRequest(
            tenant_id=tenant_id,
            vault_name=vault_name,
            vault_id=vault_id,
            manifest=manifest,
            notes=sync_notes,
            import_run_id=job_id,
        )
        sync_service = ObsidianSyncService(pool=scoped_pool, config=config)
        sync_result = await sync_service.sync(sync_request)

        graph_result_data: dict[str, Any] = {}
        if getattr(config, "rag_obsidian_graph_enabled", False):
            try:
                graph_materializer = ObsidianGraphMaterializer(pool=scoped_pool, config=config)
                graph_notes = graph_notes_from_sync_notes(
                    tenant_id=tenant_id,
                    vault_id=vault_id,
                    vault_name=vault_name,
                    notes=sync_notes,
                    document_ids_by_path=await _obsidian_document_ids_by_path(
                        scoped_pool,
                        tenant_id=tenant_id,
                        vault_id=vault_id,
                        source_hashes_by_path=source_hashes_by_path,
                    ),
                )
                stale_note_paths = set(getattr(sync_result, "stale_note_paths", []) or [])
                if graph_notes or stale_note_paths:
                    graph_result = await graph_materializer.materialize_notes(
                        graph_notes,
                        graph_write_request_id=f"obsidian-sync:{job_id}:vault:{vault_id}:materialize-notes:v1",
                        stale_note_paths=stale_note_paths,
                        tenant_id=tenant_id,
                        vault_id=vault_id,
                    )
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


def _obsidian_notes_select_sql(*, filter_note_path: bool = False) -> str:
    note_filter = "AND s.metadata #>> '{obsidian,note_path}' = $3" if filter_note_path else ""
    legacy_note_filter = (
        "AND d.metadata #>> '{obsidian,note_path}' = $3" if filter_note_path else ""
    )
    occurrence_chunk_count = """
                    (SELECT COUNT(DISTINCT chunk_ref)
                     FROM (
                         SELECT COALESCE(o.id, c.id) AS chunk_ref
                         FROM rag_child_chunks c
                         LEFT JOIN rag_chunk_occurrences o
                           ON o.tenant_id = c.tenant_id
                          AND o.chunk_id = c.id
                          AND o.document_id = d.id
                         WHERE c.tenant_id = d.tenant_id
                           AND (c.document_id = d.id OR o.document_id = d.id)
                     ) note_chunks) AS chunk_count"""
    return f"""
            SELECT d.id, d.tenant_id, 'obsidian' AS collection,
                   COALESCE(s.file_name, d.title) AS title,
                   COALESCE(d.metadata, '{{}}'::jsonb)
                       || jsonb_build_object('obsidian', s.metadata->'obsidian') AS metadata,
                   d.created_at, d.updated_at,
                   s.metadata #>> '{{obsidian,note_path}}' AS note_sort_key,
{occurrence_chunk_count},
                   (SELECT COUNT(*) FROM rag_relations r
                    WHERE r.tenant_id = d.tenant_id
                      AND COALESCE(r.metadata #>> '{{obsidian,stale}}', 'false') != 'true'
                      AND (r.metadata #>> '{{obsidian,vault_id}}') = (s.metadata #>> '{{obsidian,vault_id}}')
                      AND (r.metadata->>'source_note_path' = s.metadata #>> '{{obsidian,note_path}}'
                           OR r.metadata->>'target_note_path' = s.metadata #>> '{{obsidian,note_path}}')) AS graph_edge_count
            FROM rag_document_sources s
            JOIN rag_documents d ON d.tenant_id = s.tenant_id AND d.id = s.document_id
            JOIN rag_document_collections dc
              ON dc.tenant_id = s.tenant_id
             AND dc.document_id = s.document_id
             AND dc.collection = 'obsidian'
            WHERE s.tenant_id = $1
              AND s.metadata ? 'obsidian'
              AND s.metadata #>> '{{obsidian,sync_schema_version}}' = 'obsidian-sync/v1'
              AND s.metadata #>> '{{obsidian,vault_id}}' IS NOT NULL
              AND s.metadata #>> '{{obsidian,note_path}}' IS NOT NULL
              AND s.metadata #>> '{{obsidian,source_hash}}' IS NOT NULL
              AND s.metadata #>> '{{obsidian,source_hash}}' = d.hash_sha256
              AND COALESCE(s.metadata #>> '{{obsidian,stale}}', 'false') != 'true'
              AND ($2::text IS NULL OR s.metadata #>> '{{obsidian,vault_id}}' = $2)
              {note_filter}
            UNION ALL
            SELECT d.id, d.tenant_id, d.collection, d.title, d.metadata, d.created_at, d.updated_at,
                   d.metadata #>> '{{obsidian,note_path}}' AS note_sort_key,
{occurrence_chunk_count},
                   (SELECT COUNT(*) FROM rag_relations r
                    WHERE r.tenant_id = d.tenant_id
                      AND COALESCE(r.metadata #>> '{{obsidian,stale}}', 'false') != 'true'
                      AND (r.metadata #>> '{{obsidian,vault_id}}') = (d.metadata #>> '{{obsidian,vault_id}}')
                      AND (r.metadata->>'source_note_path' = d.metadata #>> '{{obsidian,note_path}}'
                           OR r.metadata->>'target_note_path' = d.metadata #>> '{{obsidian,note_path}}')) AS graph_edge_count
            FROM rag_documents d
            WHERE d.tenant_id = $1
              AND d.collection = 'obsidian'
              AND d.metadata ? 'obsidian'
              AND d.metadata #>> '{{obsidian,sync_schema_version}}' = 'obsidian-sync/v1'
              AND d.metadata #>> '{{obsidian,vault_id}}' IS NOT NULL
              AND d.metadata #>> '{{obsidian,note_path}}' IS NOT NULL
              AND d.metadata #>> '{{obsidian,source_hash}}' IS NOT NULL
              AND d.metadata #>> '{{obsidian,source_hash}}' = d.hash_sha256
              AND COALESCE(d.metadata #>> '{{obsidian,stale}}', 'false') != 'true'
              AND ($2::text IS NULL OR d.metadata #>> '{{obsidian,vault_id}}' = $2)
              {legacy_note_filter}
              AND NOT EXISTS (
                  SELECT 1
                  FROM rag_document_sources active_s
                  JOIN rag_document_collections active_dc
                    ON active_dc.tenant_id = active_s.tenant_id
                   AND active_dc.document_id = active_s.document_id
                   AND active_dc.collection = 'obsidian'
                  JOIN rag_documents active_d
                    ON active_d.tenant_id = active_s.tenant_id
                   AND active_d.id = active_s.document_id
                  WHERE active_s.tenant_id = d.tenant_id
                    AND active_s.document_id = d.id
                    AND active_s.metadata ? 'obsidian'
                    AND active_s.metadata #>> '{{obsidian,sync_schema_version}}' = 'obsidian-sync/v1'
                    AND active_s.metadata #>> '{{obsidian,vault_id}}' = d.metadata #>> '{{obsidian,vault_id}}'
                    AND active_s.metadata #>> '{{obsidian,source_hash}}' = d.metadata #>> '{{obsidian,source_hash}}'
                    AND active_s.metadata #>> '{{obsidian,source_hash}}' = active_d.hash_sha256
                    AND COALESCE(active_s.metadata #>> '{{obsidian,stale}}', 'false') != 'true'
              )
            ORDER BY updated_at DESC, note_sort_key, id
            """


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
    db_pool = _content_pool_for_tenant(
        db_pool, await _authorized_route_tenant(request, pool=db_pool)
    )
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    vault_path = body.vault_path
    _validate_obsidian_local_path(vault_path)
    manifest = acquire_local_obsidian_vault_snapshot(
        vault_path, body.vault_id or "default", body.vault_name or body.vault_id or "Obsidian Vault"
    )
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
    db_pool = _content_pool_for_tenant(
        db_pool, await _authorized_route_tenant(request, pool=db_pool)
    )
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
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
    pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    pool = _content_pool_for_tenant(pool, tenant_id)
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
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
    pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    vault_id = request.query_params.get("vault_id")
    pool = _content_pool_for_tenant(pool, tenant_id)
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            _obsidian_notes_select_sql(),
            tenant_id,
            vault_id,
        )
    return {"api_version": "v1", "notes": [_obsidian_note_payload(row) for row in rows]}


@app.get("/v1/obsidian/notes/{vault_id}/{note_path:path}")
async def v1_obsidian_note_detail(
    vault_id: str, note_path: str, request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]
):
    pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    pool = _content_pool_for_tenant(pool, tenant_id)
    if pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            _obsidian_notes_select_sql(filter_note_path=True),
            tenant_id,
            vault_id,
            note_path,
        )
    if not rows:
        raise HTTPException(status_code=404, detail={"reason": "obsidian_note_not_found"})
    if len(rows) > 1:
        raise HTTPException(status_code=409, detail={"reason": "ambiguous_obsidian_note_source"})
    return {"api_version": "v1", "note": _obsidian_note_payload(rows[0])}


def create_wiki_export_service(config: RAGConfig | None = None, pool: Any | None = None) -> Any:
    from triple_hybrid_rag.export import (  # noqa: PLC0415
        AsyncPGWikiExportSnapshotRepository,
        WikiExportService,
    )

    repository = AsyncPGWikiExportSnapshotRepository(config or get_settings(), pool=pool)
    return WikiExportService(repository=repository)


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


def _wiki_export_workflow_metadata(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "collection": job.get("collection"),
        "checksum": job.get("checksum"),
        "file_count": job.get("file_count", 0),
        "byte_size": job.get("byte_size", 0),
        "schema_version": job.get("schema_version", "wiki_export.v1"),
        "download_url": job.get("download_url"),
        "zip_base64": base64.b64encode(job.get("zip_bytes", b"")).decode("ascii"),
        "error": job.get("error"),
    }


def _wiki_export_from_workflow_row(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    metadata = _json_value(_row_get(row, "metadata", {}) or {})
    payload = _json_value(_row_get(row, "payload", {}) or {})
    zip_value = metadata.get("zip_base64") or ""
    try:
        zip_bytes = base64.b64decode(str(zip_value).encode("ascii"), validate=True)
    except Exception:
        zip_bytes = b""
    job = {
        "job_id": str(_row_get(row, "job_id")),
        "tenant_id": str(_row_get(row, "tenant_id")),
        "collection": metadata.get("collection", payload.get("collection")),
        "status": str(_row_get(row, "status")),
        "checksum": metadata.get("checksum"),
        "file_count": int(metadata.get("file_count") or 0),
        "byte_size": int(metadata.get("byte_size") or len(zip_bytes)),
        "schema_version": metadata.get("schema_version", "wiki_export.v1"),
        "download_url": metadata.get(
            "download_url", f"/v1/exports/wiki/{_row_get(row, 'job_id')}/download"
        ),
        "zip_bytes": zip_bytes,
        "error": metadata.get("error") or _row_get(row, "error"),
    }
    if (created_at := _iso_or_none(_row_get(row, "created_at"))) is not None:
        job["created_at"] = created_at
    if (updated_at := _iso_or_none(_row_get(row, "updated_at"))) is not None:
        job["updated_at"] = updated_at
    return job


async def _persist_wiki_export_job(pool: Any | None, job: dict[str, Any]) -> None:
    if pool is None:
        return
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO rag_workflow_jobs (
                job_id, tenant_id, workflow_name, status, active_step, completed_steps,
                payload, metadata, error
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
            ON CONFLICT (tenant_id, job_id) DO UPDATE SET
                status = EXCLUDED.status,
                payload = EXCLUDED.payload,
                metadata = EXCLUDED.metadata,
                error = EXCLUDED.error,
                updated_at = now()
            """,
            job["job_id"],
            job["tenant_id"],
            "wiki_export",
            job["status"],
            None,
            json.dumps(["bundle"]),
            json.dumps({"collection": job.get("collection")}),
            json.dumps(_wiki_export_workflow_metadata(job)),
            json.dumps(job.get("error")) if job.get("error") else None,
        )


async def _load_wiki_export_job(
    pool: Any | None, *, tenant_id: str, job_id: str
) -> dict[str, Any] | None:
    if pool is None:
        return None
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT job_id, tenant_id, workflow_name, status, payload, metadata, error,
                   created_at, updated_at
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2 AND workflow_name = $3
            """,
            tenant_id,
            job_id,
            "wiki_export",
        )
    return _wiki_export_from_workflow_row(row)


def _wiki_zip_bytes(bundle: Any) -> bytes:
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, content in sorted(bundle.logical_files.items()):
            archive.writestr(path, content)
    return buffer.getvalue()


@app.post("/v1/exports/wiki", status_code=201)
async def v1_create_wiki_export(
    body: WikiExportRequest,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    raw_pool = _db_pool if db_pool is not None else None
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    pool = db_pool or _content_pool_for_tenant(raw_pool, tenant_id)
    collection = body.collection
    job_id = f"wiki-export-{uuid.uuid4()}"
    factory = create_wiki_export_service
    parameters: Any
    try:
        parameters = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "config" in parameters or "pool" in parameters:
        service = factory(config=await _effective_tenant_config(raw_pool, tenant_id), pool=pool)
    else:
        service = factory()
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
    try:
        await _persist_wiki_export_job(pool, job)
    except Exception as exc:
        if pool is not None and not _header_auth_fallback_enabled(pool):
            logger.exception("Wiki export job persistence failed")
            raise HTTPException(
                status_code=503, detail={"reason": "export_job_persistence_failed"}
            ) from exc
        logger.warning("Wiki export job persistence unavailable: %s", exc)
    _prune_wiki_export_jobs()
    wiki_export_jobs[job_id] = job
    return {"api_version": "v1", "export": _wiki_export_public(job)}


@app.get("/v1/exports/wiki/{job_id}")
async def v1_get_wiki_export(
    job_id: str, request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
):
    raw_pool = _db_pool if db_pool is not None else None
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    pool = db_pool or _content_pool_for_tenant(raw_pool, tenant_id)
    job = await _load_wiki_export_job(pool, tenant_id=tenant_id, job_id=job_id)
    if job is None:
        job = wiki_export_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"reason": "export_job_not_found"})
    if job["tenant_id"] != tenant_id:
        raise HTTPException(status_code=403, detail={"reason": "export_job_tenant_mismatch"})
    return {"api_version": "v1", "export": _wiki_export_public(job)}


@app.get("/v1/exports/wiki/{job_id}/download")
async def v1_download_wiki_export(
    job_id: str, request: Request, db_pool: Annotated[Any, Depends(get_optional_db_pool)]
):
    import io

    raw_pool = _db_pool if db_pool is not None else None
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    pool = db_pool or _content_pool_for_tenant(raw_pool, tenant_id)
    job = await _load_wiki_export_job(pool, tenant_id=tenant_id, job_id=job_id)
    if job is None:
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
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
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
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Query traces unavailable")
    try:
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT trace_id, tenant_id, query_text,
                       results_json, provider_metadata, created_at
                FROM rag_query_traces
                WHERE tenant_id = $1
                ORDER BY created_at DESC
                """,
                tenant_id,
            )
    except Exception:
        logger.warning("Query traces database read failed")
        raise HTTPException(status_code=503, detail="Query traces unavailable") from None
    return {
        "api_version": "v1",
        "traces": [
            {
                "trace_id": _row_get(row, "trace_id"),
                "tenant_id": _row_get(row, "tenant_id"),
                "query": _row_get(row, "query_text", _row_get(row, "query")),
                "steps": _trace_steps_from_row(row),
                "metadata": _trace_metadata_from_row(row),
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
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=503, detail="Query traces unavailable")
    try:
        async with db_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT trace_id, tenant_id, query_text,
                       results_json, provider_metadata, created_at
                FROM rag_query_traces
                WHERE tenant_id = $1 AND trace_id = $2
                """,
                tenant_id,
                trace_id,
            )
    except Exception:
        logger.warning("Query trace database read failed")
        raise HTTPException(status_code=503, detail="Query traces unavailable") from None
    if row is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return {
        "api_version": "v1",
        "trace": {
            "trace_id": _row_get(row, "trace_id"),
            "tenant_id": _row_get(row, "tenant_id"),
            "query": _row_get(row, "query_text", _row_get(row, "query")),
            "steps": _trace_steps_from_row(row),
            "metadata": _trace_metadata_from_row(row),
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
    db_pool = db_pool or await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    auth_user = getattr(getattr(request, "state", None), "auth_user", None)
    subject = (
        str(getattr(auth_user, "email", "") or getattr(auth_user, "user_id", ""))
        if auth_user is not None
        else DEFAULT_SUBJECT_ID
    )
    metadata = body.model_dump(exclude_none=True)
    metadata.pop("subject", None)
    submission = FeedbackSubmission(
        trace_id=body.trace_id,
        target_kind=body.target_kind,
        target_id=body.target_id,
        rating=body.rating,
        outcome=body.outcome,
        tags=tuple(body.tags),
        comment=body.comment,
        metadata=metadata,
    )
    try:
        record = await DashboardFeedbackRepository(db_pool).submit(
            submission, tenant_id=tenant_id, subject=subject
        )
    except FeedbackValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    feedback = record.to_public_dict()
    persistence = feedback["persistence"]
    if persistence.get("status") != "persisted":
        raise HTTPException(
            status_code=503,
            detail={"reason": "feedback_persistence_unavailable", "persistence": persistence},
        )
    return {"api_version": "v1", "feedback": feedback}


@app.get("/v1/documents/{document_id}/details")
async def v1_document_details(document_id: str, request: Request):
    return {"api_version": "v1", **await get_document_details(document_id, request)}


@app.delete("/v1/documents/{document_id}")
async def v1_document_delete(document_id: str, request: Request):
    return await delete_document(document_id, request)


@app.get("/v1/database/entities")
async def v1_database_entities(request: Request):
    return {"api_version": "v1", **await list_entities(request)}


@app.get("/v1/graphs/entities/{entity_id}")
async def v1_graph_entity(entity_id: str, request: Request):
    return {"api_version": "v1", **await get_entity_details(entity_id, request)}


@app.get("/v1/chunks/{chunk_id}/image")
async def v1_chunk_image(chunk_id: str, request: Request):
    db_pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT image_data, modality FROM rag_child_chunks WHERE id = $1 AND tenant_id = $2",
                    uuid.UUID(chunk_id),
                    tenant_id,
                )
            if row and _row_get(row, "image_data"):
                return Response(content=bytes(_row_get(row, "image_data")), media_type="image/png")
        except Exception:
            pass
    return await get_chunk_image(chunk_id, request)


@app.get("/v1/documents/{document_id}/download")
async def v1_document_download(document_id: str, request: Request):
    db_pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is not None:
        try:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT file_name, file_path FROM rag_documents WHERE id = $1 AND tenant_id = $2",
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
            if row is not None and _row_get(row, "file_path"):
                file_path = Path(str(_row_get(row, "file_path")))
                if not file_path.is_absolute():
                    file_path = DOCUMENT_STORAGE_DIR / file_path
                if file_path.exists():
                    return FileResponse(
                        path=str(file_path),
                        filename=file_name or file_path.name,
                        media_type="application/octet-stream",
                    )
            raise HTTPException(status_code=404, detail=_tenant_not_found_detail("document"))
        except HTTPException:
            raise
        except Exception:
            pass
    return await download_document(document_id, request)


@app.get("/v1/ingestion/review/candidate-facts")
async def list_candidate_facts(request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]):
    """List candidate facts with optional filters for entity, object, status, relation_type."""
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is None:
        return {"candidate_facts": []}
    try:
        config = await _effective_tenant_config(db_pool, tenant_id)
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
                SELECT cf.fact_id, cf.tenant_id, cf.document_id, cf.chunk_id, cf.occurrence_id,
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
            await enrich_candidate_fact_review_payloads(
                conn,
                tenant_id=tenant_id,
                config=config,
                candidate_facts=candidate_facts,
            )
            await _attach_claim_context(conn, tenant_id, candidate_facts)

        return {"candidate_facts": candidate_facts}

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, detail={"reason": "candidate_facts_unavailable"}) from exc


@app.get("/v1/ingestion/review/candidate-facts/{fact_id}")
async def get_candidate_fact(
    fact_id: str, request: Request, db_pool: Annotated[Any, Depends(get_db_pool)]
):
    """Get a single candidate fact by id."""
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is None:
        raise HTTPException(status_code=404, detail="Candidate fact not found")
    try:
        async with db_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT cf.fact_id, cf.tenant_id, cf.document_id, cf.chunk_id, cf.occurrence_id,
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

        candidate_fact = _candidate_fact_payload(row)
        config = await _effective_tenant_config(db_pool, tenant_id)
        async with db_pool.acquire() as conn:
            await enrich_candidate_fact_review_payloads(
                conn,
                tenant_id=tenant_id,
                config=config,
                candidate_facts=[candidate_fact],
            )
            await _attach_claim_context(conn, tenant_id, [candidate_fact])
        return {"candidate_fact": candidate_fact}

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, detail={"reason": "candidate_facts_unavailable"}) from exc


async def _review_transition(
    fact_id: str,
    tenant_id: str,
    new_status: str,
    reviewed_by: str,
    reason: str | None,
    *,
    expected_status: str | None = None,
    expected_fingerprint: str | None = None,
    override_reason: str | None = None,
    promoted_relation_id: str | None = None,
    supersedes_fact_id: str | None = None,
) -> dict[str, Any]:
    """Shared transition logic for candidate fact lifecycle."""
    raw_pool = await _resolve_db_pool()
    scoped_pool = _content_pool_for_tenant(raw_pool, tenant_id)
    if scoped_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    del promoted_relation_id
    runtime = FactReviewRuntime(
        pool=scoped_pool,
        tenant_id=tenant_id,
        reviewed_by=reviewed_by,
        config=await _effective_tenant_config(raw_pool, tenant_id),
    )
    return await review_candidate_fact_transition(
        fact_id,
        runtime=runtime,
        new_status=cast(Any, new_status),
        reason=reason,
        expected_status=expected_status,
        expected_fingerprint=expected_fingerprint,
        override_reason=override_reason,
        supersedes_fact_id=supersedes_fact_id,
    )


@app.post("/v1/ingestion/review/candidate-facts/{fact_id}/approve")
async def approve_candidate_fact(fact_id: str, body: ReviewApproveRequest, request: Request):
    """Approve a candidate fact (move to approved status)."""
    tenant_id = await _authorized_route_tenant(request)
    await _require_admin_or_owner_role(request)
    reviewed_by = _review_subject_from_request(request)

    return await _review_transition(
        fact_id=fact_id,
        tenant_id=tenant_id,
        new_status="approved",
        reviewed_by=reviewed_by,
        reason=body.reason,
        expected_status=body.expected_status,
        override_reason=body.override_reason,
        expected_fingerprint=body.expected_fingerprint,
    )


@app.post("/v1/ingestion/review/candidate-facts/{fact_id}/reject")
async def reject_candidate_fact(fact_id: str, body: ReviewRejectRequest, request: Request):
    """Reject a candidate fact (terminal)."""
    tenant_id = await _authorized_route_tenant(request)
    await _require_admin_or_owner_role(request)
    reviewed_by = _review_subject_from_request(request)

    return await _review_transition(
        fact_id=fact_id,
        tenant_id=tenant_id,
        new_status="rejected",
        reviewed_by=reviewed_by,
        reason=body.reason,
        expected_status=body.expected_status,
        expected_fingerprint=body.expected_fingerprint,
    )


@app.post("/v1/ingestion/review/candidate-facts/{fact_id}/promote")
async def promote_candidate_fact(fact_id: str, body: ReviewPromoteRequest, request: Request):
    """Promote a candidate fact to canonical (requires approved status)."""
    tenant_id = await _authorized_route_tenant(request)
    await _require_admin_or_owner_role(request)
    reviewed_by = _review_subject_from_request(request)

    return await _review_transition(
        fact_id=fact_id,
        tenant_id=tenant_id,
        new_status="promoted",
        reviewed_by=reviewed_by,
        reason=body.reason,
        expected_status=body.expected_status or "approved",
        expected_fingerprint=body.expected_fingerprint,
    )


@app.post("/v1/ingestion/review/candidate-facts/{fact_id}/supersede")
async def supersede_candidate_fact(fact_id: str, body: ReviewSupersedeRequest, request: Request):
    """Mark a candidate fact as superseded (terminal)."""
    tenant_id = await _authorized_route_tenant(request)
    await _require_admin_or_owner_role(request)
    reviewed_by = _review_subject_from_request(request)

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
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)
    if db_pool is None:
        return {"candidate_facts": []}
    try:
        config = await _effective_tenant_config(db_pool, tenant_id)
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT cf.fact_id, cf.tenant_id, cf.document_id, cf.chunk_id, cf.occurrence_id,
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
            await enrich_candidate_fact_review_payloads(
                conn,
                tenant_id=tenant_id,
                config=config,
                candidate_facts=candidate_facts,
            )
            await _attach_claim_context(conn, tenant_id, candidate_facts)
        return {"candidate_facts": candidate_facts}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, detail={"reason": "candidate_facts_unavailable"}) from exc


@app.post("/v1/review/decide")
async def short_review_decide(body: ReviewDecideRequest, request: Request):
    """Short alias: decide on a candidate fact (approve or reject)."""
    tenant_id = await _authorized_route_tenant(request)
    await _require_admin_or_owner_role(request)
    reviewed_by = _review_subject_from_request(request)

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
        override_reason=body.override_reason,
        expected_fingerprint=body.expected_fingerprint,
    )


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
        "database_url",
        "auth_database_url",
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
        "extraction_readiness": _json_value(row.get("readiness_payload") or {}).get(
            "entity_extraction"
        ),
        "readiness_payload": {
            "entity_extraction": _json_value(row.get("readiness_payload") or {}).get(
                "entity_extraction"
            )
        },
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
    local["default_base_url"] = str(
        getattr(config, "local_vrag_llm_api_base", "") or "https://localhost:8087/v1"
    )
    local["default_model"] = "Qwen3.5-4B-Q4_K_M.gguf"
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


def _is_blocked_provider_address(host: str) -> bool:
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return (
        address.is_loopback
        or address.is_private
        or address.is_link_local
        or address.is_unspecified
        or address.is_multicast
        or address.is_reserved
    )


def _is_metadata_hostname(host: str) -> bool:
    normalized = host.rstrip(".").lower()
    return normalized in {"metadata.google.internal"} or "169.254.169.254" in normalized


def validate_provider_endpoint_url(
    url: str,
    *,
    allow_http: bool = False,
    allow_local_loopback: bool = False,
    require_local_loopback: bool = False,
    resolve_hostname: bool = False,
) -> str:
    """Validate and normalize provider endpoint URLs before storage or probes."""

    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise ValueError("provider endpoint URL must be absolute http(s)")
    if parsed.username or parsed.password:
        raise ValueError("provider endpoint URL must not include credentials")
    if parsed.scheme == "http" and not allow_http:
        raise ValueError("provider endpoint URL must use https")

    host = parsed.hostname.lower()
    if _is_metadata_hostname(host):
        raise ValueError("provider endpoint URL host is blocked")

    is_loopback = _is_loopback_host(host)
    if require_local_loopback and not is_loopback:
        raise ValueError("provider endpoint URL must use a loopback host")
    if is_loopback and not allow_local_loopback:
        raise ValueError("provider endpoint URL uses a blocked address")
    if _is_blocked_provider_address(host) and not (allow_local_loopback and is_loopback):
        raise ValueError("provider endpoint URL uses a blocked address")

    if resolve_hostname and not is_loopback:
        try:
            addr_info = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ValueError("provider endpoint URL host could not be resolved") from exc
        for _family, _type, _proto, _canonname, sockaddr in addr_info:
            address = str(sockaddr[0])
            if _is_blocked_provider_address(address):
                raise ValueError("provider endpoint URL resolved to a blocked address")

    normalized_path = parsed.path.rstrip("/")
    return urlunparse(
        parsed._replace(
            scheme=parsed.scheme.lower(),
            netloc=(
                f"{parsed.hostname.lower()}:{parsed.port}"
                if parsed.port is not None
                else parsed.hostname.lower()
            ),
            path=normalized_path,
            params="",
            query="",
            fragment="",
        )
    )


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


def _profile_probe_base_urls(base_url: str, provider_type: str) -> list[str]:
    normalized = base_url.rstrip("/")
    if provider_type == "local_vrag":
        normalized = f"{normalized.removesuffix('/v1')}/v1"
    urls = [normalized]
    parsed = urlparse(normalized)
    if provider_type in _LOCAL_LLM_PROVIDERS and parsed.scheme == "https":
        http_base = urlunparse(parsed._replace(scheme="http"))
        urls.append(http_base)
    return urls


# ═══════════════════════════════════════════════════════════════════════════════
# LLM PROVIDER PROFILES
# ═══════════════════════════════════════════════════════════════════════════════


def _bootstrap_profile_id(tenant_id: str, provider_type: str, display_name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{tenant_id}:{provider_type}:{display_name}"))


async def ensure_bootstrap_llm_profiles(pool: Any, config: RAGConfig, tenant_id: str) -> None:
    """Create idempotent Beta LLM profile rows from legacy bootstrap fields.

    This helper only writes to an already-provisioned profile table. It does not
    run DDL and it intentionally fails closed for secrets when no provider secret
    key is configured.
    """

    if pool is None:
        return

    candidates: list[dict[str, Any]] = []
    openai_model = str(getattr(config, "openai_model", "") or "gpt-4.1-mini")
    openai_base_url = str(getattr(config, "openai_base_url", "") or "https://api.openai.com/v1")
    if (
        getattr(config, "rag_llm_provider", "") == "openai"
        or getattr(config, "openai_api_key", "")
        or getattr(config, "openai_base_url", "")
        or getattr(config, "openai_model", "")
    ):
        candidates.append(
            {
                "provider_type": "openai_compatible",
                "display_name": "Bootstrap OpenAI-compatible",
                "base_url": openai_base_url,
                "model": openai_model,
            }
        )

    if getattr(config, "local_vrag_api_base", "") and getattr(config, "local_vrag_llm_model", ""):
        candidates.append(
            {
                "provider_type": "local_vrag",
                "display_name": "Bootstrap Local VRAG",
                "base_url": "https://localhost:8087/v1",
                "model": "Qwen3.5-4B-Q4_K_M.gguf",
            }
        )

    if not candidates:
        return

    async with pool.acquire() as conn:
        existing_rows = await conn.fetch(
            "SELECT tenant_id, provider_type, display_name FROM rag_llm_provider_profiles WHERE tenant_id = $1",
            tenant_id,
        )
        existing_keys = {
            (
                str(_row_get(row, "tenant_id")),
                str(_row_get(row, "provider_type")),
                str(_row_get(row, "display_name")),
            )
            for row in existing_rows
        }
        now = datetime.now(UTC)
        for candidate in candidates:
            natural_key = (
                tenant_id,
                candidate["provider_type"],
                candidate["display_name"],
            )
            if natural_key in existing_keys:
                continue
            await conn.execute(
                """
                INSERT INTO rag_llm_provider_profiles (
                    id, tenant_id, provider_type, display_name, base_url, model,
                    config, has_api_key, secret_updated_at, is_active,
                    readiness_status, readiness_checked_at, created_at, updated_at,
                    api_key
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
                """,
                _bootstrap_profile_id(
                    tenant_id, candidate["provider_type"], candidate["display_name"]
                ),
                tenant_id,
                candidate["provider_type"],
                candidate["display_name"],
                candidate["base_url"],
                candidate["model"],
                json.dumps({"source": "legacy_bootstrap"}),
                False,
                None,
                False,
                "not_ready",
                None,
                now,
                now,
                None,
            )
            existing_keys.add(natural_key)


@app.get("/v1/llm-profiles")
async def list_llm_profiles(
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """List LLM provider profiles for the current tenant plus catalog presets."""

    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)

    kind = request.query_params.get("kind")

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
            rows = []
            warnings.append("DB unavailable (profiles: tenant-scoped pool unavailable)")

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
    Query parameter ``kind`` is required: 'llm', 'embedding', 'reranker', or 'ocr'.
    """
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)

    kind: str | None = request.query_params.get("kind")
    if not kind:
        raise HTTPException(status_code=400, detail="Missing required query parameter: kind")
    if kind not in ("llm", "embedding", "reranker", "ocr"):
        raise HTTPException(
            status_code=400, detail="kind must be one of: llm, embedding, reranker, ocr"
        )

    legacy_options: list[dict[str, str]] = (
        []
        if kind == "ocr"
        else [
            {"value": "jina", "label": "Jina AI (legacy)"},
            {"value": "local", "label": "Local (legacy)"},
        ]
    )

    profiles: list[dict[str, Any]] = []

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT id, display_name, provider_kind, model, readiness_status,
                           readiness_checked_at, readiness_payload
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
            rows = []

        for row in rows:
            if kind == "llm" and not _profile_is_fresh(dict(row)):
                continue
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
        raise HTTPException(
            status_code=503, detail={"reason": "provider_profiles_unavailable"}
        ) from None

    return {
        "profiles": profiles,
        "legacy_options": legacy_options,
    }


@app.post("/v1/llm-profiles", status_code=201)
async def create_llm_profile(
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Create a new LLM provider profile for the current tenant.

    api_key is encrypted at rest via provider_secrets.encrypt_secret().
    """

    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    await _require_admin_or_owner_role(request, db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)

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
            raise HTTPException(status_code=503, detail="Database unavailable")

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

    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)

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
            raise HTTPException(status_code=503, detail="Database unavailable")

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

    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    await _require_admin_or_owner_role(request, db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)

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
            raise HTTPException(status_code=503, detail="Database unavailable")

        if existing is None:
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

        # --- Kind-aware validation ---
        existing_kind = _row_get(existing, "provider_kind", "llm") or "llm"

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
        new_provider_type = body.get("provider_type", _row_get(existing, "provider_type"))
        new_display_name = body.get("display_name", _row_get(existing, "display_name"))
        new_base_url = body.get("base_url", _row_get(existing, "base_url"))
        new_model = body.get("model", _row_get(existing, "model"))

        # Kind-specific fields (null clears)
        new_dimensions = body.get("dimensions", _row_get(existing, "dimensions"))
        new_task_query = body.get("task_query", _row_get(existing, "task_query"))
        new_task_passage = body.get("task_passage", _row_get(existing, "task_passage"))
        new_top_n = body.get("top_n", _row_get(existing, "top_n"))
        new_is_active = bool(body.get("is_active", _row_get(existing, "is_active", False)))

        raw_config = body.get("config")
        if raw_config is not None:
            new_config = _strip_config_secrets(raw_config if isinstance(raw_config, dict) else {})
        else:
            new_config = _strip_config_secrets(
                _row_get(existing, "config", {})
                if isinstance(_row_get(existing, "config", {}), dict)
                else {}
            )

        # Secret handling
        api_key = body.get("api_key")
        secret_ciphertext = _row_get(existing, "secret_ciphertext")
        secret_key_id = _row_get(existing, "secret_key_id")
        has_api_key = bool(_row_get(existing, "has_api_key", False))
        secret_updated_at = _row_get(existing, "secret_updated_at")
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
        readiness_status = _row_get(existing, "readiness_status", "not_ready")
        readiness_checked_at = _row_get(existing, "readiness_checked_at")
        readiness_payload = _json_value(_row_get(existing, "readiness_payload"))
        profile_config_changed = (
            body.get("provider_type") is not None
            or body.get("base_url") is not None
            or body.get("model") is not None
            or body.get("config") is not None
        )
        if profile_config_changed or secret_changed:
            readiness_status = "not_ready"
            readiness_checked_at = None
            readiness_payload = {}
        if body.get("is_active") and not _profile_is_fresh(
            {
                "provider_kind": existing_kind,
                "readiness_status": readiness_status,
                "readiness_checked_at": readiness_checked_at,
                "readiness_payload": readiness_payload,
            }
        ):
            new_is_active = False

        if db_pool:
            async with db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET provider_type = $1, display_name = $2, base_url = $3, model = $4,
                        config = $5, secret_ciphertext = $6, secret_key_id = $7,
                        has_api_key = $8, secret_updated_at = $9,
                        is_active = $10, readiness_status = $11, readiness_checked_at = $12,
                        readiness_payload = $13, updated_at = $14,
                        dimensions = $17, task_query = $18, task_passage = $19, top_n = $20
                    WHERE tenant_id = $15 AND id = $16::uuid AND id = $21::uuid
                      AND deleted_at IS NULL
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
                    new_is_active,
                    readiness_status,
                    readiness_checked_at,
                    json.dumps(readiness_payload) if readiness_payload is not None else None,
                    now,
                    tenant_id,
                    profile_id,
                    new_dimensions,
                    new_task_query,
                    new_task_passage,
                    new_top_n,
                    profile_id,
                )
        else:
            raise HTTPException(status_code=503, detail="Database unavailable")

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
                "is_active": new_is_active,
                "readiness_status": readiness_status,
                "readiness_checked_at": readiness_checked_at,
                "dimensions": new_dimensions,
                "task_query": new_task_query,
                "task_passage": new_task_passage,
                "top_n": new_top_n,
                "created_at": _row_get(existing, "created_at"),
                "updated_at": now,
            }
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/v1/llm-profiles/{profile_id}")
async def delete_llm_profile(
    profile_id: str,
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)],
):
    """Soft-delete an LLM provider profile. Deactivates if active."""

    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    await _require_admin_or_owner_role(request, db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)

    try:
        existing_kind = "llm"
        if db_pool:
            async with db_pool.acquire() as conn:
                existing = await conn.fetchrow(
                    """
                    SELECT provider_kind FROM rag_llm_provider_profiles
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                )
                if existing is not None:
                    existing_kind = str(_row_get(existing, "provider_kind", "llm") or "llm")
                result = await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET deleted_at = CURRENT_TIMESTAMP, is_active = FALSE,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = $1::uuid AND tenant_id = $2 AND deleted_at IS NULL
                    """,
                    profile_id,
                    tenant_id,
                )
        else:
            raise HTTPException(status_code=503, detail="Database unavailable")

        # result is "UPDATE N" — parse to check if any rows affected
        if result and "UPDATE 0" in str(result):
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

        if existing_kind != "llm":
            return Response(status_code=204)

        return {
            "status": "deleted",
            "deleted": True,
            "profile_id": profile_id,
            "active_profile_id": None,
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/llm-profiles/{profile_id}/extraction-readiness")
async def check_entity_extraction_profile_readiness(profile_id: str, request: Request):
    from triple_hybrid_rag.extraction_profiles import (
        ExtractionProfileError,
        check_extraction_readiness,
    )

    pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=pool)
    await _require_admin_or_owner_role(request, pool=pool)
    try:
        profile_uuid = uuid.UUID(profile_id)
    except ValueError as exc:
        raise HTTPException(422, detail={"reason": "invalid_profile_id"}) from exc
    config = await _effective_tenant_config(pool, tenant_id)
    config = config.model_copy(update={"rag_entity_extraction_profile_id": profile_uuid})
    scoped = _content_pool_for_tenant(pool, tenant_id)
    try:
        proof = await check_extraction_readiness(config, scoped, tenant_id)
    except ExtractionProfileError as exc:
        raise HTTPException(409, detail={"reason": exc.reason}) from exc
    if scoped is None:
        raise HTTPException(503, detail="Database unavailable")
    snapshot = await _persist_provider_readiness_snapshot(
        scoped,
        tenant_id=tenant_id,
        readiness={
            **proof,
            "ready": proof["status"] == "ready",
            "provider_kind": "llm",
            "provider_name": "entity_extraction",
            "profile_id": profile_id,
            "actor": _subject_from_request(request),
        },
    )
    return {
        "profile_id": profile_id,
        "tenant_id": tenant_id,
        "readiness": proof,
        "extraction_readiness": proof,
        "snapshot_id": snapshot["snapshot_id"],
    }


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
    import httpx

    from triple_hybrid_rag.provider_secrets import decrypt_secret, secret_key_available

    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    await _require_admin_or_owner_role(request, db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)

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
            raise HTTPException(status_code=503, detail="Database unavailable")

        if row is None:
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    config = await _effective_tenant_config(db_pool, tenant_id, provider_kinds=())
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

    used_core_probe = False
    if (
        configured
        and safe
        and condition_status["Authenticated"]
        and provider_type == "local_vrag"
        and provider_kind in {"embedding", "reranker", "ocr"}
    ):
        used_core_probe = True
        try:
            from triple_hybrid_rag.providers import config_with_profile_overrides

            effective_config = config_with_profile_overrides(
                config,
                provider_kind,
                {"provider_name": "local_vrag", "model": profile_model, "api_base": base_url},
            )
            probe = await _local_vrag_core_health_check(provider_kind, effective_config)
            inference = (probe or {}).get("inference")
            if not isinstance(inference, dict):
                inference = {}
            probe_ready = bool((probe or {}).get("ready")) and bool(inference.get("ok"))
            connection_attempted = True
            condition_status["Reachable"] = probe_ready
            condition_status["ModelCompatible"] = probe_ready
            if provider_kind == "embedding":
                dimensions_val = profile.get("dimensions")
                observed_dimensions = inference.get("dimensions")
                condition_status["DimensionsCompatible"] = bool(
                    not dimensions_val
                    or observed_dimensions is None
                    or int(observed_dimensions) == int(dimensions_val)
                )
            details["core_health_check"] = _redact_readiness_payload(probe or {})
            if not probe_ready:
                reason = (
                    (probe or {}).get("error")
                    or inference.get("reason")
                    or "inference_probe_failed"
                )
                details.setdefault("reasons", {})["Reachable"] = "core_health_check_failed"
                details.setdefault("reasons", {})["ModelCompatible"] = str(reason)
                warnings.append("Reachable:core_health_check_failed")
                warnings.append("ModelCompatible:inference_probe_failed")
        except Exception as exc:
            connection_attempted = True
            condition_status["Reachable"] = False
            condition_status["ModelCompatible"] = False
            if provider_kind == "embedding":
                condition_status.setdefault("DimensionsCompatible", False)
            details["error"] = str(exc)

    if configured and safe and condition_status["Authenticated"] and not used_core_probe:
        try:
            verify_tls = should_verify_tls_for_url(base_url)
            async with httpx.AsyncClient(timeout=15.0, verify=verify_tls) as client:
                if provider_kind in {"embedding", "reranker"}:
                    expected_dimensions: int | None = None
                    if provider_kind == "embedding" and profile.get("dimensions"):
                        expected_dimensions = int(profile["dimensions"])
                    connection_attempted = True
                    probe = await probe_provider_readiness(
                        client=client,
                        provider_kind=provider_kind,
                        provider_name=provider_type,
                        endpoint_url=base_url,
                        model=profile_model,
                        expected_dimensions=expected_dimensions,
                        headers=headers,
                    )
                    _apply_profile_contract_probe(condition_status, details, warnings, probe)

                # ── OCR probe ───────────────────────────────────────────
                elif provider_kind == "ocr":
                    condition_status["ModelCompatible"] = False
                    condition_status["Reachable"] = False
                    details.setdefault("reasons", {})["ModelCompatible"] = "ocr_probe_unsupported"
                    warnings.append("ModelCompatible:ocr_probe_unsupported")

                # Saved LLM profiles must complete the same inference contract.
                else:
                    attempt_urls = _profile_probe_base_urls(base_url, provider_type)
                    for attempt_url in attempt_urls:
                        try:
                            connection_attempted = True
                            probe = await probe_provider_readiness(
                                client=client,
                                provider_kind="llm",
                                provider_name=provider_type,
                                endpoint_url=attempt_url,
                                model=profile_model,
                                headers=headers,
                            )
                        except (httpx.TimeoutException, httpx.RequestError):
                            if attempt_url == attempt_urls[-1]:
                                raise
                            continue
                        _apply_profile_contract_probe(condition_status, details, warnings, probe)
                        break

        except Exception as exc:
            condition_status["Reachable"] = False
            condition_status["ModelCompatible"] = False
            if provider_kind == "embedding":
                condition_status.setdefault("DimensionsCompatible", False)
            details["error"] = str(exc)
    if not configured or not safe or not condition_status["Authenticated"]:
        condition_status["Reachable"] = False
        condition_status.setdefault("Authenticated", False if requires_api_key else True)
        condition_status["ModelCompatible"] = False
        if not configured:
            details.setdefault("reasons", {})["Configured"] = "missing_base_url_or_model"
        elif not safe:
            details.setdefault("reasons", {})["EndpointSafe"] = "unsafe_endpoint"

    ordered_names = [
        "Configured",
        "PolicyAllowed",
        "EndpointSafe",
        "Reachable",
        "Authenticated",
        "ModelCompatible",
        "DimensionsCompatible",
    ]
    condition_status = {
        name: condition_status[name] for name in ordered_names if name in condition_status
    }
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

    try:
        if not db_pool:
            raise HTTPException(status_code=503, detail="Database unavailable")
        async with db_pool.acquire() as conn:
            result = await conn.execute(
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
        if "UPDATE 0" in str(result):
            raise HTTPException(status_code=404, detail="LLM provider profile not found")
        if "UPDATE 1" not in str(result):
            raise HTTPException(status_code=503, detail="Readiness persistence unavailable")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail="Readiness persistence unavailable") from None

    result = _redact_profile(
        {
            "id": profile["id"],
            "tenant_id": profile["tenant_id"],
            "provider_type": profile.get("provider_type"),
            "display_name": profile.get("display_name"),
            "base_url": profile.get("base_url"),
            "model": profile.get("model"),
            "config": _strip_config_secrets(
                cast(
                    dict[str, Any],
                    profile.get("config") if isinstance(profile.get("config"), dict) else {},
                )
            ),
            "has_api_key": bool(profile.get("has_api_key")),
            "secret_updated_at": profile.get("secret_updated_at"),
            "is_active": bool(profile.get("is_active")),
            "readiness_status": readiness_status,
            "readiness_checked_at": now,
            "provider_kind": profile.get("provider_kind"),
            "dimensions": profile.get("dimensions"),
            "task_query": profile.get("task_query"),
            "task_passage": profile.get("task_passage"),
            "top_n": profile.get("top_n"),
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

    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    await _require_admin_or_owner_role(request, db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)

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

                    # Activation and runtime require the same fresh inference evidence.
                    if not _profile_is_fresh(dict(profile)):
                        raise HTTPException(
                            status_code=400,
                            detail={"reason": "profile_readiness_not_fresh"},
                        )

                    # Deactivate all other same-kind tenant profiles
                    await conn.execute(
                        """
                        UPDATE rag_llm_provider_profiles
                        SET is_active = FALSE, updated_at = $3
                        WHERE tenant_id = $1 AND deleted_at IS NULL
                          AND id != $2::uuid
                          AND provider_kind = $4
                        """,
                        tenant_id,
                        profile_id,
                        now,
                        profile["provider_kind"],
                    )

                    # Activate this one
                    await conn.execute(
                        """
                        UPDATE rag_llm_provider_profiles
                        SET is_active = TRUE, updated_at = $3
                        WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                        """,
                        tenant_id,
                        profile_id,
                        now,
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
            raise HTTPException(status_code=503, detail="Database unavailable")

        if updated is None:
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

        updated_profile = dict(updated)
        updated_profile["is_active"] = True
        return _redact_profile(updated_profile)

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

    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    await _require_admin_or_owner_role(request, db_pool)
    db_pool = _content_pool_for_tenant(db_pool, tenant_id)

    now = datetime.now(UTC)

    try:
        if db_pool:
            async with db_pool.acquire() as conn:
                result = await conn.execute(
                    """
                    UPDATE rag_llm_provider_profiles
                    SET is_active = FALSE, updated_at = $3
                    WHERE tenant_id = $1 AND id = $2::uuid AND deleted_at IS NULL
                    """,
                    tenant_id,
                    profile_id,
                    now,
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
            raise HTTPException(status_code=503, detail="Database unavailable")

        if updated is None:
            raise HTTPException(status_code=404, detail="LLM provider profile not found")

        updated_profile = dict(updated)
        updated_profile["is_active"] = False
        return _redact_profile(updated_profile)

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ═══════════════════════════════════════════════════════════════════════════════
# STARTUP
# ═══════════════════════════════════════════════════════════════════════════════


async def _tenant_ingestion_job_counts(*, tenant_id: str, pool: Any | None) -> dict[str, int]:
    scoped_pool = _content_pool_for_tenant(pool, tenant_id)
    if scoped_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    counts = {"total": 0, "pending": 0, "processing": 0, "completed": 0, "failed": 0}
    async with scoped_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT status, COUNT(*)::INTEGER AS count
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND workflow_name = $2
            GROUP BY status
            """,
            tenant_id,
            "dashboard_ingestion",
        )
    for row in rows:
        status = _public_dashboard_ingestion_status(_row_get(row, "status", ""))
        count = int(_row_get(row, "count", 0) or 0)
        counts["total"] += count
        if status in counts:
            counts[status] += count
    return counts


@app.get("/api/metrics")
async def get_metrics(request: Request):
    """Get pipeline metrics filtered by the authorized tenant."""
    raw_pool = await _resolve_db_pool()
    tenant_id = await _authorized_route_tenant(request, pool=raw_pool)
    config = await _effective_tenant_config(raw_pool, tenant_id, provider_kinds=())
    stats = await get_database_stats(request)
    job_counts = await _tenant_ingestion_job_counts(tenant_id=tenant_id, pool=raw_pool)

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
        "ingestion_jobs": job_counts,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ANSWER STREAMING (SSE)
# ═══════════════════════════════════════════════════════════════════════════════


def _sse_frame(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, sort_keys=True, separators=(',', ':'))}\n\n"


async def _canonical_query_sse_events(
    query: str,
    request: Request,
    tenant_id: str,
    db_pool: Any | None,
    *,
    config: RAGConfig,
    collection: str = "general",
):
    user = getattr(request.state, "auth_user", None)
    subject_id = str(getattr(user, "user_id", "") or _subject_from_request(request))
    async with aclosing(
        chat_stream_events(
            query=query,
            agent="default",
            collection=collection,
            thread_id=None,
            deps=DashboardChatRuntimeDeps(
                config=config,
                request=request,
                tenant_id=tenant_id,
                subject_id=subject_id,
                db_pool=db_pool,
                policy_service=_policy_service,
                canonical_query_runner=_run_canonical_query,
                retrieval_request_cls=DashboardRetrievalRequest,
                sse_frame=_sse_frame,
                history_recorder=_record_query_history,
            ),
        )
    ) as events:
        async for frame in events:
            yield frame


@app.get("/v1/query/stream")
async def query_stream(
    query: str,
    request: Request,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    collection: str = "general",
    db_pool: Annotated[Any, Depends(get_optional_db_pool)] = None,
):
    raw_pool = db_pool or await _resolve_db_pool()
    resolved_tenant = await _authorized_route_tenant(request, tenant_id, pool=raw_pool)
    scoped_pool = _content_pool_for_tenant(raw_pool, resolved_tenant)
    effective_config = await _effective_tenant_config(raw_pool, resolved_tenant)
    events = _canonical_query_sse_events(
        query, request, resolved_tenant, scoped_pool, config=effective_config, collection=collection
    )
    return StreamingResponse(
        events,
        media_type="text/event-stream",
    )


@app.get("/v1/chat/stream")
async def chat_stream(
    query: str,
    request: Request,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    agent: str = "default",
    collection: str = "general",
    thread_id: str | None = None,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)] = None,
):
    raw_pool = db_pool or await _resolve_db_pool()
    resolved_tenant = await _authorized_route_tenant(request, tenant_id, pool=raw_pool)
    scoped_pool = _content_pool_for_tenant(raw_pool, resolved_tenant)
    effective_config = await _effective_tenant_config(raw_pool, resolved_tenant)
    provider_factory = getattr(app.state, "chat_llm_provider_factory", None)
    user = getattr(request.state, "auth_user", None)
    subject_id = str(
        getattr(user, "user_id", "") or _subject_from_request(request, fallback="chat-stream")
    )
    budget_binding = await _budget_binding_for_request(
        request, effective_config, resolved_tenant, scoped_pool
    )
    from dashboard.backend.budget_runtime import build_authorized_llm_factory  # noqa: PLC0415

    provider_factory = build_authorized_llm_factory(
        config=effective_config,
        tenant_id=resolved_tenant,
        subject_id=subject_id,
        pool=scoped_pool,
        budget_binding=budget_binding,
        provider_factory=provider_factory if callable(provider_factory) else None,
    )
    events = chat_stream_events(
        query=query,
        agent=agent,
        collection=collection,
        thread_id=thread_id,
        deps=DashboardChatRuntimeDeps(
            config=effective_config,
            request=request,
            tenant_id=resolved_tenant,
            subject_id=subject_id,
            db_pool=scoped_pool,
            policy_service=_policy_service,
            canonical_query_runner=_run_canonical_query,
            retrieval_request_cls=DashboardRetrievalRequest,
            sse_frame=_sse_frame,
            history_recorder=_record_query_history,
            provider_factory=provider_factory if callable(provider_factory) else None,
            workflow_database_url=resolve_workflow_database(effective_config).value,
        ),
    )
    return StreamingResponse(
        events,
        media_type="text/event-stream",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# GPU TELEMETRY
# ═══════════════════════════════════════════════════════════════════════════════


@app.get("/v1/telemetry/gpu")
async def gpu_telemetry_stream(
    request: Request,
    db_pool: Annotated[Any, Depends(get_optional_db_pool)] = None,
):
    """Return one bounded SSE snapshot per GPU via optional ``pynvml``."""
    tenant_id = await _authorized_route_tenant(request, pool=db_pool)
    config = await _effective_tenant_config(db_pool, tenant_id)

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
            for i in range(device_count):
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                except (pynvml.NVMLError, StopIteration):
                    return
                try:
                    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                except (pynvml.NVMLError, StopIteration):
                    temp = 0

                data = {
                    "available": True,
                    "device_index": i,
                    "memory_utilization_mb": round(mem_info.used / (1024 * 1024), 1),
                    "gpu_utilization_pct": util.gpu,
                    "temperature_c": temp,
                }
                yield f"data: {json.dumps(data)}\n\n"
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
    """Query history backed by PostgreSQL, or memory when no pool is configured."""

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
            "id": str(_query_trace_record_id(tenant_id, trace_id) if trace_id else uuid.uuid4()),
            "trace_id": trace_id or str(uuid.uuid4()),
            "tenant_id": tenant_id,
            "user_id": user_id,
            "query_text": query_text,
            "query": query_text,
            "collection": collection,
            "top_k": top_k,
            "results_count": results_count,
            "results_json": results_json or {},
            "provider_metadata": {
                **(provider_metadata or {}),
                "history_results_count": results_count,
            },
            "created_at": now,
            "timestamp": now.isoformat(),
        }

        if self.pool is not None:
            try:
                await self._add_db(record)
            except HTTPException:
                raise
            except Exception:
                logger.warning("Query history database write failed")
                raise HTTPException(status_code=503, detail="Query history unavailable") from None
            return record

        async with self._lock:
            if trace_id:
                for existing in self._records:
                    if existing["id"] == record["id"]:
                        return existing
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
            except HTTPException:
                raise
            except Exception:
                logger.warning("Query history database read failed")
                raise HTTPException(status_code=503, detail="Query history unavailable") from None

        async with self._lock:
            records = list(self._records)
        if tenant_id is not None:
            records = [r for r in records if r.get("tenant_id") == tenant_id]
        sorted_records = sorted(records, key=lambda e: e.get("timestamp", ""), reverse=True)
        return {
            "entries": [_history_public_record(record) for record in sorted_records[:limit]],
            "total": len(sorted_records),
        }

    async def clear(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Clear query history, optionally scoped to a tenant."""
        if self.pool is not None:
            try:
                return await self._clear_db(tenant_id=tenant_id)
            except HTTPException:
                raise
            except Exception:
                logger.warning("Query history database clear failed")
                raise HTTPException(status_code=503, detail="Query history unavailable") from None

        async with self._lock:
            if tenant_id is not None:
                before = len(self._records)
                self._records[:] = [r for r in self._records if r.get("tenant_id") != tenant_id]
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
            except HTTPException:
                raise
            except Exception:
                logger.warning("Query history database delete failed")
                raise HTTPException(status_code=503, detail="Query history unavailable") from None

        async with self._lock:
            for i, entry in enumerate(self._records):
                if entry.get("id") == entry_id:
                    if tenant_id is not None and entry.get("tenant_id") != tenant_id:
                        raise HTTPException(status_code=404, detail="History entry not found")
                    self._records.pop(i)
                    return {"deleted": entry_id, "status": "deleted"}
        raise HTTPException(status_code=404, detail="History entry not found")

    async def _add_db(self, record: dict[str, Any]) -> None:
        pool = _content_pool_for_tenant(self._require_pool(), str(record["tenant_id"]))
        if pool is None:
            raise RuntimeError("Query history store database pool is not configured")
        query = """
            INSERT INTO rag_query_traces (
                id, trace_id, tenant_id, user_id, query_text, collection, top_k,
                results_json, provider_metadata, created_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8::JSONB, $9::JSONB, $10)
            ON CONFLICT (id) DO NOTHING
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
                record.get("created_at"),
            )

    async def _get_history_db(
        self, *, tenant_id: str | None = None, limit: int = 50
    ) -> dict[str, Any]:
        pool = self._require_pool()
        if tenant_id is not None:
            pool = _content_pool_for_tenant(pool, tenant_id)
            if pool is None:
                raise RuntimeError("Query history store database pool is not configured")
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
            pool = _content_pool_for_tenant(pool, tenant_id)
            if pool is None:
                raise RuntimeError("Query history store database pool is not configured")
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
            pool = _content_pool_for_tenant(pool, tenant_id)
            if pool is None:
                raise RuntimeError("Query history store database pool is not configured")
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
    results = _json_value(row["results_json"])
    metadata = _json_value(row["provider_metadata"])
    saved_count = metadata.get("history_results_count")
    legacy_results = results.get("results", [])
    results_count = (
        saved_count
        if isinstance(saved_count, int) and not isinstance(saved_count, bool) and saved_count >= 0
        else len(legacy_results)
        if isinstance(legacy_results, list)
        else 0
    )
    return {
        "id": str(row["id"]),
        "trace_id": str(row["trace_id"]),
        "tenant_id": str(row["tenant_id"]),
        "user_id": str(row["user_id"]) if row["user_id"] else None,
        "query": row["query_text"],
        "results_count": results_count,
        "results_json": results,
        "provider_metadata": metadata,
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


def _history_public_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": record["id"],
        "query": record.get("query") or record.get("query_text") or "",
        "results_count": int(record.get("results_count", 0) or 0),
        "timestamp": record.get("timestamp") or datetime.now(UTC).isoformat(),
    }


_query_history_store: QueryHistoryStore | None = QueryHistoryStore()
query_history: list[dict[str, Any]] = cast(QueryHistoryStore, _query_history_store)._records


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
    tenant_id = await _authorized_route_tenant(request, pool=_db_pool)
    return await get_query_history_store().get_history(tenant_id=tenant_id, limit=limit)


@app.post("/v1/history")
async def add_history(entry: HistoryEntry, request: Request):
    """Add a query to history."""
    tenant_id = await _authorized_route_tenant(request, pool=_db_pool)
    record = await get_query_history_store().add(
        tenant_id=tenant_id,
        query_text=entry.query,
        results_count=entry.results_count,
    )
    if entry.timestamp is not None:
        record["timestamp"] = entry.timestamp
    return _history_public_record(record)


@app.delete("/v1/history")
async def clear_history(request: Request):
    """Clear all query history."""
    tenant_id = await _authorized_route_tenant(request, pool=_db_pool)
    return await get_query_history_store().clear(tenant_id=tenant_id)


@app.delete("/v1/history/{entry_id}")
async def delete_history_entry(entry_id: uuid.UUID, request: Request):
    """Delete a single history entry by ID."""
    tenant_id = await _authorized_route_tenant(request, pool=_db_pool)
    return await get_query_history_store().delete_entry(str(entry_id), tenant_id=tenant_id)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

_mount_mcp_http_transport(get_settings())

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
