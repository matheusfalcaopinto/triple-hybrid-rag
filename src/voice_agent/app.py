"""
FastAPI Application for Pipecat Voice Agent

This is the main FastAPI application that handles Twilio webhooks and WebSocket
connections for the Pipecat-based voice agent.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from html import escape
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import JSONResponse, Response

from . import config as runtime_config
from .config import SETTINGS
from .logging_config import configure_logging
from .media_session import MediaSessionProtocolError, bind_twilio_call_data
from .security import redact_phone, require_service_bearer, validate_twilio_callback

if TYPE_CHECKING:
    from .call_validation.scope import CallTestScope
    from .call_validation.store import SuiteStore
    from .runtime_mvp_session import RuntimeMvpSession
    from .tools._crm_scope import ResolvedCrmScope

# Configure logging
configure_logging()
logger = logging.getLogger("voice_agent_pipecat.app")

# ══════════════════════════════════════════════════════════════════════════════
# Call Mapping Cache
# ══════════════════════════════════════════════════════════════════════════════
# Stores caller phone by Twilio CallSid to transfer data from incoming-call 
# webhook to WebSocket handler. This is needed because Twilio may strip 
# query params when connecting to the WebSocket.
# Format: {call_sid: {"caller_phone": str, "timestamp": float, "token_hash": str}}
_call_mapping: Dict[str, Dict[str, Any]] = {}
_CALL_MAPPING_TTL = 300  # 5 minutes TTL for cleanup
_MEDIA_SESSION_TOKEN_BYTES = 32
_WHATSAPP_TRANSPORT_CLOSE_TIMEOUT_SECONDS = 5.0


class DuplicateSessionError(RuntimeError):
    """Raised when a call SID already has an active media session."""


def _suite_store() -> SuiteStore | None:
    """Open only the run explicitly selected by the local launcher."""
    run_dir = os.environ.get("VOICE_AGENT_SUITE_RUN", "").strip()
    if not run_dir:
        return None
    from .call_validation.store import SuiteStore

    return SuiteStore(run_dir)


def _bind_suite_call(call_sid: str, phone: str, direction: str) -> CallTestScope | None:
    """Called only after validating the Twilio callback signature."""
    try:
        store = _suite_store()
        if store is None:
            return None
        if direction in {"outbound-api", "outbound-dial"}:
            direction = "outbound"
        with closing(store):
            return store.bind_call(call_sid, phone, direction)
    except (ValueError, RuntimeError, OSError) as exc:
        logger.warning("Call suite rejected callback binding (%s)", type(exc).__name__)
        raise HTTPException(status_code=403, detail="call suite binding rejected") from exc


def _hash_media_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _cleanup_expired_call_mappings(now: float | None = None) -> None:
    current_time = now or time.time()
    expired_keys = [
        call_sid
        for call_sid, mapping in _call_mapping.items()
        if current_time - float(mapping.get("timestamp", 0)) > _CALL_MAPPING_TTL
    ]
    for call_sid in expired_keys:
        del _call_mapping[call_sid]


def _register_call_mapping(
    call_sid: str,
    caller_phone: str,
    *,
    call_type: str = "inbound_support",
) -> str:
    """Register an expected Twilio call and return its one-time media token."""
    _cleanup_expired_call_mappings()
    token = secrets.token_urlsafe(_MEDIA_SESSION_TOKEN_BYTES)
    _call_mapping[str(call_sid)] = {
        "caller_phone": str(caller_phone),
        "call_type": str(call_type),
        "timestamp": time.time(),
        "token_hash": _hash_media_session_token(token),
    }
    return token


def _consume_call_mapping_details(call_sid: str, token: str) -> tuple[str, str] | None:
    """Consume an expected Twilio media session and return trusted call metadata."""
    _cleanup_expired_call_mappings()
    mapping = _call_mapping.get(call_sid)
    if not mapping or not token:
        return None

    expected_hash = str(mapping.get("token_hash", ""))
    supplied_hash = _hash_media_session_token(token)
    if not expected_hash or not secrets.compare_digest(supplied_hash, expected_hash):
        return None

    del _call_mapping[call_sid]
    caller_phone = str(mapping.get("caller_phone", ""))
    call_type = str(mapping.get("call_type", "inbound_support"))
    return caller_phone, call_type


def _consume_call_mapping(call_sid: str, token: str) -> str | None:
    """Consume the one-time media token for a Twilio call and return the caller phone."""
    details = _consume_call_mapping_details(call_sid, token)
    return details[0] if details else None


def _media_token_from_call_data(call_data: Mapping[str, Any]) -> str:
    """Extract Twilio Stream customParameters from Pipecat-parsed call data."""
    body = call_data.get("body")
    if not isinstance(body, Mapping):
        return ""

    token = body.get("media_token")
    if isinstance(token, str):
        return token

    start = body.get("start")
    custom_parameters = start.get("customParameters") if isinstance(start, Mapping) else None
    if not isinstance(custom_parameters, Mapping):
        custom_parameters = body.get("customParameters")
    if not isinstance(custom_parameters, Mapping):
        return ""

    token = custom_parameters.get("media_token")
    return token if isinstance(token, str) else ""


def _websocket_scheme_from_http_scheme(scheme: str | None) -> str:
    """Return a WebSocket URL scheme from an HTTP or WebSocket scheme setting."""
    normalized = (scheme or "wss").lower()
    if normalized == "https":
        return "wss"
    if normalized == "http":
        return "ws"
    if normalized in {"wss", "ws"}:
        return normalized
    return "wss"


def _require_legacy_twilio_runtime_enabled() -> None:
    if not SETTINGS.legacy_twilio_runtime_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="legacy Twilio runtime is disabled",
        )


def _resolve_runtime_crm_scope() -> ResolvedCrmScope | None:
    try:
        from .tools._crm_scope import CrmScopeError, resolve_standalone_crm_scope

        return resolve_standalone_crm_scope(SETTINGS)
    except CrmScopeError as exc:
        logger.info("CRM scope unavailable for root runtime: %s", exc.code)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application lifespan manager with eager pre-initialization.
    
    This pre-loads resources at startup to eliminate per-call initialization delays:
    - MCP Tools: Loaded once and cached for instant access
    - Audio Clips: Pre-loaded and Base64-encoded for direct WebSocket injection
    - Silero VAD: Model downloaded and warmed up
    
    Expected improvement: Reduce call startup latency from 2-3s to <100ms
    """
    import time
    startup_start = time.monotonic()
    
    logger.info("═" * 60)
    logger.info("Starting Voice Agent Pipecat - Pre-initialization Phase")
    logger.info("═" * 60)
    
    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 1: Pre-load MCP Tools (eliminates ~300-500ms per call)
    # ══════════════════════════════════════════════════════════════════════════
    cached_tools = None
    cached_handlers = None
    
    if SETTINGS.eager_tool_loading:
        try:
            from .tools import get_all_tools, get_tool_handlers
            
            tools_start = time.monotonic()
            cached_tools = get_all_tools()
            cached_handlers = get_tool_handlers()
            tools_time = (time.monotonic() - tools_start) * 1000
            
            logger.info(
                "✓ Tools pre-loaded: %d tools in %.1fms",
                len(cached_tools), tools_time
            )
        except Exception as e:
            logger.warning("Tool pre-loading failed (will load per-call): %s", e)
    else:
        logger.info("⊘ Eager tool loading disabled")
    
    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 2: Pre-load Greeting Audio (eliminates ~50-100ms per call)
    # ══════════════════════════════════════════════════════════════════════════
    if SETTINGS.greeting_audio_enabled:
        try:
            from .services.pre_recorded import get_clip_frames, preload_all_clips
            
            audio_start = time.monotonic()
            await preload_all_clips()
            audio_time = (time.monotonic() - audio_start) * 1000
            
            # Verify greeting is loaded
            greeting_frames = get_clip_frames(SETTINGS.greeting_audio_clip)
            if greeting_frames:
                logger.info(
                    "✓ Audio pre-loaded: %s = %d frames (~%.1fs) in %.1fms",
                    SETTINGS.greeting_audio_clip,
                    len(greeting_frames),
                    len(greeting_frames) * 0.02,
                    audio_time
                )
            else:
                logger.warning("⚠ Greeting audio clip not found: %s", SETTINGS.greeting_audio_clip)
        except Exception as e:
            logger.warning("Audio pre-loading failed (will load per-call): %s", e)
    else:
        logger.info("⊘ Greeting audio disabled")
    
    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 3: Warm up Silero VAD Model (eliminates ~200-500ms on first call)
    # ══════════════════════════════════════════════════════════════════════════
    try:
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        
        vad_start = time.monotonic()
        # Creating an instance downloads and loads the model
        _vad_warmup = SileroVADAnalyzer()
        # Explicitly delete to free memory (model will be cached for next use)
        del _vad_warmup
        vad_time = (time.monotonic() - vad_start) * 1000
        
        logger.info("✓ Silero VAD model pre-loaded in %.1fms", vad_time)
    except Exception as e:
        logger.warning("VAD warmup failed (will load on first call): %s", e)
    
    # ══════════════════════════════════════════════════════════════════════════
    # Store cached resources in app.state for instant access during calls
    # ══════════════════════════════════════════════════════════════════════════
    app.state.cached_tools = cached_tools
    app.state.cached_handlers = cached_handlers
    app.state.startup_complete = True
    
    total_time = (time.monotonic() - startup_start) * 1000
    logger.info("═" * 60)
    logger.info(
        "Pre-initialization complete in %.1fms - Ready for calls",
        total_time
    )
    logger.info("LLM Model: %s", SETTINGS.openai_model)
    logger.info("TTS provider: %s, model: %s", SETTINGS.tts_provider, _tts_model())
    logger.info("Cartesia STT: %s", SETTINGS.cartesia_stt_model)
    logger.info("VAD Threshold: %s", SETTINGS.vad_threshold)
    logger.info("═" * 60)
    
    yield
    
    # Shutdown
    logger.info("Shutting down Voice Agent Pipecat")

# Create FastAPI app
app = FastAPI(
    title="Voice Agent Pipecat",
    description="Pipecat-based real-time voice agent",
    version="0.1.0",
    lifespan=lifespan,
)


# ──────────────────────────────────────────────────────────────────────────────
# Application State & Session Management
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SessionInfo:
    """Information about an active call session."""
    
    call_sid: str
    caller_phone: str
    trace_id: str
    start_time: float = field(default_factory=time.monotonic)
    status: str = "active"
    provider_status: Optional[str] = None
    amd_classification: Optional[str] = None
    outcome_classification: Optional[str] = None
    voicemail_classification: Optional[str] = None
    failure_class: Optional[str] = None
    stream_sid: Optional[str] = None


class AppState:
    """Application state tracker with session management."""
    
    def __init__(self) -> None:
        self.active_calls: int = 0
        self.is_draining: bool = False
        self.total_calls_handled: int = 0
        self.sessions: Dict[str, SessionInfo] = {}
        self._lock = asyncio.Lock()
        
    _instance: Optional["AppState"] = None
    
    @classmethod
    def get(cls) -> "AppState":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    async def add_session(
        self,
        call_sid: str,
        caller_phone: str,
        trace_id: str,
        stream_sid: Optional[str] = None,
    ) -> SessionInfo:
        """Add a new session."""
        async with self._lock:
            if call_sid in self.sessions:
                raise DuplicateSessionError(f"session already active for call_sid={call_sid}")
            session = SessionInfo(
                call_sid=call_sid,
                caller_phone=caller_phone,
                trace_id=trace_id,
                stream_sid=stream_sid,
            )
            self.sessions[call_sid] = session
            self.active_calls += 1
            self.total_calls_handled += 1
            return session

    async def bind_session_stream(
        self,
        call_sid: str,
        stream_sid: str,
    ) -> Optional[SessionInfo]:
        """Attach a validated Twilio stream SID to an active session."""
        async with self._lock:
            session = self.sessions.get(call_sid)
            if session is None:
                return None
            session.stream_sid = stream_sid
            return session
    
    async def remove_session(
        self,
        call_sid: str,
        *,
        expected_session: Optional[SessionInfo] = None,
    ) -> Optional[SessionInfo]:
        """Remove a session and return its info."""
        async with self._lock:
            if expected_session is not None and self.sessions.get(call_sid) is not expected_session:
                return None
            session = self.sessions.pop(call_sid, None)
            if session:
                self.active_calls = max(0, self.active_calls - 1)
                session.status = "ended"
            return session
    
    def get_session(self, call_sid: str) -> Optional[SessionInfo]:
        """Get session info by call_sid."""
        return self.sessions.get(call_sid)

    async def update_session_lifecycle(
        self,
        call_sid: str,
        *,
        status: Optional[str] = None,
        provider_status: Optional[str] = None,
        amd_classification: Optional[str] = None,
        outcome_classification: Optional[str] = None,
        voicemail_classification: Optional[str] = None,
        failure_class: Optional[str] = None,
    ) -> Optional[SessionInfo]:
        """Update lifecycle metadata for an active session."""
        async with self._lock:
            session = self.sessions.get(call_sid)
            if session is None:
                return None
            if status is not None:
                session.status = status
            if provider_status is not None:
                session.provider_status = provider_status
            if amd_classification is not None:
                session.amd_classification = amd_classification
            if outcome_classification is not None:
                session.outcome_classification = outcome_classification
            if voicemail_classification is not None:
                session.voicemail_classification = voicemail_classification
            if failure_class is not None:
                session.failure_class = failure_class
            return session


# ──────────────────────────────────────────────────────────────────────────────
# Health & Metrics Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/")
def index() -> Dict[str, Any]:
    """Root endpoint."""
    return {"ok": True, "message": "voice_agent_pipecat", "framework": "pipecat"}


@app.get("/healthz")
def health() -> JSONResponse:
    """Liveness probe."""
    return JSONResponse({"status": "ok"}, status_code=200)


def _tts_model() -> str:
    return (
        SETTINGS.local_tts_model
        if SETTINGS.tts_provider == "ai-local"
        else SETTINGS.cartesia_tts_model
    )


def _tts_configuration_issues() -> list[str]:
    if SETTINGS.tts_provider == "ai-local":
        from .services.local_tts_config import validate_local_tts_settings

        # Configuration only, not a live provider health/inference check.
        return validate_local_tts_settings(SETTINGS)
    return [] if SETTINGS.cartesia_voice_id else ["cartesia_voice_id_missing"]


@app.get("/readyz")
def ready() -> JSONResponse:
    """Readiness probe - checks if all services are configured."""
    issues: list[str] = []
    
    if not SETTINGS.openai_api_key:
        issues.append("openai_api_key_missing")
    if not SETTINGS.cartesia_api_key:
        issues.append("cartesia_api_key_missing")
    issues.extend(_tts_configuration_issues())
    if not SETTINGS.supabase_url:
        issues.append("supabase_url_missing")
    if not SETTINGS.supabase_service_role_key:
        issues.append("supabase_service_role_key_missing")
    
    if issues:
        return JSONResponse(
            {"status": "not_ready", "issues": issues},
            status_code=503,
        )
    
    return JSONResponse({"status": "ready"}, status_code=200)


@app.get("/info")
def info() -> Dict[str, Any]:
    """Application info endpoint with session details."""
    state = AppState.get()
    manual_call_issues: list[str] = []
    if not SETTINGS.legacy_twilio_runtime_enabled:
        manual_call_issues.append("legacy_twilio_runtime_disabled")
    if not SETTINGS.app_public_domain:
        manual_call_issues.append("app_public_domain_missing")
    if not all(
        (
            SETTINGS.twilio_account_sid,
            SETTINGS.twilio_auth_token,
            SETTINGS.twilio_phone_number,
        )
    ):
        manual_call_issues.append("twilio_configuration_missing")
    if not SETTINGS.openai_api_key:
        manual_call_issues.append("llm_configuration_missing")
    if not SETTINGS.cartesia_api_key or _tts_configuration_issues():
        manual_call_issues.append("voice_configuration_missing")

    return {
        "version": "0.1.0",
        "framework": "pipecat",
        "status": "draining" if state.is_draining else "active",
        "active_calls": state.active_calls,
        "total_calls_handled": state.total_calls_handled,
        "config": {
            "llm_model": SETTINGS.openai_model,
            "tts_provider": SETTINGS.tts_provider,
            "tts_model": _tts_model(),
            "stt_model": SETTINGS.cartesia_stt_model,
            "latency": {
                "correlated_turns": SETTINGS.latency_correlated_turns,
                "parallel_startup": (
                    SETTINGS.latency_parallel_startup and SETTINGS.tts_provider == "cartesia"
                ),
                "playback_telemetry": SETTINGS.latency_playback_telemetry,
                "vad_stop_ms": SETTINGS.vad_min_silence_ms,
                "tts_buffer_ms": (
                    SETTINGS.cartesia_max_buffer_delay_ms
                    if SETTINGS.tts_provider == "cartesia"
                    and SETTINGS.cartesia_text_aggregation_mode == "token" else None
                ),
            },
            "manual_twilio_ready": not manual_call_issues,
            "manual_twilio_issues": manual_call_issues,
        },
    }


@app.get("/sessions")
def list_sessions(request: Request) -> Dict[str, Any]:
    """List active sessions."""
    require_service_bearer(request)
    state = AppState.get()
    sessions = []
    current_time = time.monotonic()
    
    for call_sid, session in state.sessions.items():
        duration = current_time - session.start_time
        sessions.append({
            "call_sid": call_sid,
            "caller_phone": session.caller_phone[:6] + "****",  # Mask phone
            "duration_seconds": round(duration, 1),
            "status": session.status,
            "provider_status": session.provider_status,
            "stream_sid": session.stream_sid,
            "outcome_classification": session.outcome_classification,
            "voicemail_classification": session.voicemail_classification,
            "failure_class": session.failure_class,
        })
    
    return {
        "active_sessions": len(sessions),
        "sessions": sessions,
    }


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus metrics endpoint."""
    state = AppState.get()
    
    lines = [
        "# HELP voice_agent_active_calls Number of active calls",
        "# TYPE voice_agent_active_calls gauge",
        f"voice_agent_active_calls {state.active_calls}",
        "",
        "# HELP voice_agent_total_calls_handled Total calls handled",
        "# TYPE voice_agent_total_calls_handled counter",
        f"voice_agent_total_calls_handled {state.total_calls_handled}",
        "",
        "# HELP voice_agent_is_draining Whether the app is draining",
        "# TYPE voice_agent_is_draining gauge",
        f"voice_agent_is_draining {1 if state.is_draining else 0}",
    ]
    
    return Response(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Control Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/control/drain")
def drain(request: Request) -> JSONResponse:
    """Set application to draining mode."""
    require_service_bearer(request)
    state = AppState.get()
    state.is_draining = True
    logger.info("Application entering draining mode")
    return JSONResponse({"status": "draining", "active_calls": state.active_calls})


@app.post("/control/resume")
def resume(request: Request) -> JSONResponse:
    """Resume accepting calls after draining."""
    require_service_bearer(request)
    state = AppState.get()
    state.is_draining = False
    logger.info("Application resumed from draining mode")
    return JSONResponse({"status": "active", "active_calls": state.active_calls})


# ──────────────────────────────────────────────────────────────────────────────
# Twilio Webhook Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/")
async def incoming_call_root(request: Request) -> Response:
    """Handle POST to root (Twilio sometimes omits /incoming-call)."""
    _require_legacy_twilio_runtime_enabled()
    return await incoming_call(request)


@app.post("/incoming-call")
async def incoming_call(request: Request) -> Response:
    """
    Handle incoming Twilio call webhook.
    Returns TwiML to establish a Media Stream connection.
    """
    _require_legacy_twilio_runtime_enabled()
    form_data = await request.form()
    validate_twilio_callback(request, form_data)

    if AppState.get().is_draining:
        logger.warning("Rejecting incoming call due to draining state")
        return Response(status_code=503)
    
    # Extract caller info
    from_number = form_data.get("From", "")
    to_number = form_data.get("To", "")
    call_direction = form_data.get("Direction", "inbound")
    call_sid_twilio = form_data.get("CallSid", "")
    
    # Determine customer phone based on call direction
    if call_direction in ("outbound-api", "outbound-dial"):
        caller_phone = to_number
    else:
        caller_phone = from_number
    _bind_suite_call(str(call_sid_twilio), str(caller_phone), str(call_direction))
    
    logger.info(
        "Incoming call: From=%s, To=%s, Direction=%s, CallerPhone=%s",
        redact_phone(from_number),
        redact_phone(to_number),
        call_direction,
        redact_phone(caller_phone),
    )
    
    # Build WebSocket URL
    ws_path = SETTINGS.twilio_ws_path
    
    # Check for configured public domain (e.g. ngrok or production domain)
    if SETTINGS.app_public_domain:
        host = SETTINGS.app_public_domain
        # APP_SCHEME_OVERRIDE is shared with signed HTTP callbacks; media URLs must be WS.
        ws_protocol = _websocket_scheme_from_http_scheme(SETTINGS.app_scheme_override)
        ws_url = f"{ws_protocol}://{host}{ws_path}"
    else:
        # Fallback: Infer from request (useful for local dev without config)
        ws_protocol = "wss" if request.url.scheme == "https" else "ws"
        host = request.url.hostname or "localhost"
        port = request.url.port
        
        if port and port not in {80, 443}:
            ws_url = f"{ws_protocol}://{host}:{port}{ws_path}"
        else:
            ws_url = f"{ws_protocol}://{host}{ws_path}"
    
    # Correlate by provider identity only. Phone numbers stay server-side so
    # they do not leak through TwiML, proxy access logs, or WebSocket URLs.
    # Store call mapping for WebSocket handler lookup
    # This is needed because Twilio may not preserve query params in WebSocket
    media_token: str | None = None
    if call_sid_twilio and caller_phone:
        media_token = _register_call_mapping(
            str(call_sid_twilio),
            str(caller_phone),
            call_type=(
                "outbound_followup"
                if call_direction in ("outbound-api", "outbound-dial")
                else "inbound_support"
            ),
        )
        logger.debug(
            "Stored call mapping: %s -> %s",
            call_sid_twilio,
            redact_phone(caller_phone),
        )
    
    logger.info("Responding with stream URL: %s", ws_url)
    
    # Build TwiML response
    twiml = _build_stream_twiml(ws_url, media_token=media_token)
    return Response(content=twiml, media_type="application/xml")


def _build_stream_twiml(ws_url: str, *, media_token: str | None = None) -> str:
    """Build TwiML for Twilio Media Stream connection."""
    escaped_url = escape(ws_url)
    parameter_xml = ""
    if media_token:
        escaped_token = escape(media_token)
        parameter_xml = f'<Parameter name="media_token" value="{escaped_token}"/>'
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f'<Connect><Stream url="{escaped_url}">{parameter_xml}</Stream></Connect>'
        "</Response>"
    )


def _build_twilio_websocket_params(serializer: Any) -> Any:
    """Build Pipecat FastAPI websocket params for Twilio media streams."""
    from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

    return FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        add_wav_header=False,
        serializer=serializer,
    )


# ──────────────────────────────────────────────────────────────────────────────
# WebSocket Media Stream Handler
# ──────────────────────────────────────────────────────────────────────────────

@app.websocket(SETTINGS.twilio_ws_path)
async def media_stream(ws: WebSocket) -> None:
    """
    Handle Twilio Media Stream WebSocket connection.
    
    This is where the Pipecat pipeline runs for each call.
    
    The greeting is queued through the Pipecat pipeline so user speech can
    interrupt it with the same barge-in path used for normal bot audio.
    """
    await ws.accept()
    if not SETTINGS.legacy_twilio_runtime_enabled:
        logger.warning("Rejecting Twilio media stream because legacy runtime is disabled")
        await ws.close(code=1008, reason="legacy Twilio runtime disabled")
        return
    
    caller_phone = ""
    call_sid = "unbound"
    trace_id = str(uuid.uuid4())
    
    logger.info(
        "WebSocket connected: call_sid=%s, caller=%s, trace_id=%s",
        call_sid, redact_phone(caller_phone), trace_id,
    )
    
    state = AppState.get()
    tracked_call_sid: str | None = None
    mvp_session: RuntimeMvpSession | None = None
    
    try:
        # Use Pipecat's utility to parse initial Twilio messages
        from pipecat.runner.utils import parse_telephony_websocket
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketTransport

        from .bot import run_bot
        from .transports.validated_twilio_serializer import ValidatedTwilioFrameSerializer
        
        # parse_telephony_websocket reads the initial Twilio messages
        # and returns stream_id, call_id from the "start" event
        try:
            _, call_data = await parse_telephony_websocket(ws)
            media_token = _media_token_from_call_data(call_data)
            binding = bind_twilio_call_data(call_data)
        except MediaSessionProtocolError as exc:
            logger.warning("Rejecting Twilio media stream: %s", exc)
            await ws.close(code=1008, reason="invalid Twilio media session")
            return
        except Exception as exc:
            logger.warning("Rejecting Twilio media stream before binding: %s", exc)
            await ws.close(code=1008, reason="invalid Twilio media session")
            return
        
        stream_sid = binding.stream_sid
        twilio_call_sid = binding.call_sid
        call_sid = twilio_call_sid
        
        logger.info(
            "Twilio stream parsed: stream_sid=%s, call_sid=%s",
            stream_sid, twilio_call_sid,
        )
        
        media_details = _consume_call_mapping_details(twilio_call_sid, media_token)
        if media_details is None:
            logger.warning("Rejecting Twilio media stream with invalid or expired token")
            await ws.close(code=1008, reason="invalid media session token")
            return
        caller_phone, call_type = media_details

        suite_store = _suite_store()
        call_test_scope = None
        if suite_store is not None:
            with closing(suite_store):
                call_test_scope = suite_store.get_scope(call_sid)
        if suite_store is not None and call_test_scope is None:
            await ws.close(code=1008, reason="call suite binding missing")
            return

        try:
            await state.add_session(
                call_sid=twilio_call_sid,
                caller_phone=caller_phone,
                trace_id=trace_id,
                stream_sid=stream_sid,
            )
        except DuplicateSessionError:
            logger.warning("Rejecting duplicate active Twilio media stream: %s", twilio_call_sid)
            await ws.close(code=1008, reason="duplicate media session")
            return
        tracked_call_sid = twilio_call_sid

        profile = runtime_config.RUNTIME_PROFILE
        if profile is None and SETTINGS.runtime_profile_id != "baseline":
            await ws.close(code=1008, reason="runtime profile unavailable")
            return
        
        # ══════════════════════════════════════════════════════════════════════
        # PIPELINE CREATION
        # ══════════════════════════════════════════════════════════════════════
        
        # Create Twilio serializer
        transport: FastAPIWebsocketTransport
        if profile is not None and profile.profile_id == "mvp-core":
            from .processors.runtime_frames import CallId, CallScope, RunId, StreamId
            from .runtime_mvp_session import RuntimeMvpSession
            from .transports.observed_twilio import ObservedTwilioTransport

            evidence_dir = SETTINGS.runtime_evidence_dir
            if evidence_dir is None:
                await ws.close(code=1008, reason="runtime profile unavailable")
                return
            bound_session = RuntimeMvpSession(
                profile,
                CallScope(RunId(str(evidence_dir)), CallId(twilio_call_sid), StreamId(stream_sid)),
            )
            mvp_session = bound_session
            serializer = ValidatedTwilioFrameSerializer(
                stream_sid=stream_sid,
                call_sid=twilio_call_sid,
                account_sid=SETTINGS.twilio_account_sid,
                auth_token=SETTINGS.twilio_auth_token,
                mark_hook=bound_session.mark_hook(),
            )
            transport = ObservedTwilioTransport(
                websocket=ws,
                params=_build_twilio_websocket_params(serializer),
                observer=bound_session.observer,
            )
        else:
            from .transports.latency_twilio_serializer import LatencyTwilioFrameSerializer
            from .transports.latency_twilio_transport import LatencyTwilioTransport

            serializer_type = (
                LatencyTwilioFrameSerializer
                if SETTINGS.latency_playback_telemetry else ValidatedTwilioFrameSerializer
            )
            serializer = serializer_type(
                stream_sid=stream_sid,
                call_sid=twilio_call_sid,
                account_sid=SETTINGS.twilio_account_sid,
                auth_token=SETTINGS.twilio_auth_token,
            )
        
            transport_type = (
                LatencyTwilioTransport
                if SETTINGS.latency_playback_telemetry else FastAPIWebsocketTransport
            )
            transport = transport_type(
                websocket=ws,
                params=_build_twilio_websocket_params(serializer),
            )
        
        # Get pre-cached tools from app state (loaded at startup)
        cached_tools = getattr(app.state, "cached_tools", None)
        cached_handlers = getattr(app.state, "cached_handlers", None)
        
        # Run the bot pipeline
        await run_bot(
            transport=transport,
            caller_phone=caller_phone,
            call_sid=call_sid,
            tools=cached_tools,
            tool_handlers=cached_handlers,
            trace_id=trace_id,
            call_type=call_type,
            crm_scope=None if call_test_scope is not None else _resolve_runtime_crm_scope(),
            call_test_scope=call_test_scope,
            mvp_session=mvp_session,
        )
        
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: call_sid=%s", call_sid)
    except asyncio.CancelledError:
        logger.info("WebSocket handler cancelled: call_sid=%s", call_sid)
    except Exception as e:
        logger.exception("WebSocket error for call_sid=%s: %s", call_sid, e)
    finally:
        if mvp_session is not None:
            mvp_session.close()
        if tracked_call_sid:
            suite_store = _suite_store()
            if suite_store is not None:
                with closing(suite_store):
                    suite_store.close_call(tracked_call_sid, reason="media_handler_finished")
                    suite_store.invalidate_call(tracked_call_sid)
            ended_session = await state.remove_session(tracked_call_sid)
            if ended_session:
                duration = time.monotonic() - ended_session.start_time
                logger.info(
                    "Call ended: call_sid=%s, duration=%.1fs, active_calls=%d",
                    tracked_call_sid, duration, state.active_calls,
                )

# ──────────────────────────────────────────────────────────────────────────────
# Outbound Call & Voicemail Detection Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/amd-callback")
async def amd_callback(request: Request) -> JSONResponse:
    """
    Handle Twilio AMD (Answering Machine Detection) callback.
    This is called when Twilio determines if a human or machine answered.
    """
    _require_legacy_twilio_runtime_enabled()
    form_data = await request.form()
    validate_twilio_callback(request, form_data)
    
    call_sid = form_data.get("CallSid", "")
    answered_by = form_data.get("AnsweredBy", "unknown")
    machine_detection_duration = form_data.get("MachineDetectionDuration", "0")
    from .call_lifecycle import lifecycle_snapshot

    snapshot = lifecycle_snapshot(amd_classification=str(answered_by))
    
    logger.info(
        "AMD result: call_sid=%s answered_by=%s duration=%sms",
        call_sid, answered_by, machine_detection_duration,
    )
    
    # Get session and update with AMD result
    state = AppState.get()
    await state.update_session_lifecycle(
        str(call_sid),
        amd_classification=snapshot.amd_classification,
        outcome_classification=snapshot.outcome_classification,
        voicemail_classification=snapshot.voicemail_classification,
        failure_class=snapshot.failure_class,
    )

    if snapshot.voicemail_classification:
        logger.info(
            "Voicemail detected for call_sid=%s classification=%s",
            call_sid,
            snapshot.voicemail_classification,
        )

    return JSONResponse({
        "status": "ok",
        "answered_by": answered_by,
        "machine_detection_duration": machine_detection_duration,
        "classification": snapshot.as_dict(),
    })


@app.post("/outbound-call")
async def outbound_call_webhook(request: Request) -> Response:
    """
    TwiML webhook for outbound calls.
    Returns TwiML to connect the call to the media stream.
    """
    _require_legacy_twilio_runtime_enabled()
    form_data = await request.form()
    validate_twilio_callback(request, form_data)
    
    call_sid = form_data.get("CallSid", "")
    to_number = form_data.get("To", "")
    from_number = form_data.get("From", "")
    _bind_suite_call(str(call_sid), str(to_number), str(form_data.get("Direction", "outbound-api")))
    
    logger.info(
        "Outbound call webhook: call_sid=%s from=%s to=%s",
        call_sid,
        redact_phone(from_number),
        redact_phone(to_number),
    )
    
    # Build WebSocket URL for outbound call
    ws_path = SETTINGS.twilio_ws_path
    
    if SETTINGS.app_public_domain:
        host = SETTINGS.app_public_domain
        ws_protocol = _websocket_scheme_from_http_scheme(SETTINGS.app_scheme_override)
        ws_url = f"{ws_protocol}://{host}{ws_path}"
    else:
        # Need to have a public domain configured for outbound calls
        logger.error("APP_PUBLIC_DOMAIN not configured for outbound calls")
        return Response(
            content=(
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<Response><Say>Configuration error</Say><Hangup/></Response>"
            ),
            media_type="application/xml",
        )
    
    # Keep PII server-side; the media session binds using Twilio's call SID.
    media_token: str | None = None
    if call_sid and to_number:
        media_token = _register_call_mapping(
            str(call_sid),
            str(to_number),
            call_type="outbound_followup",
        )
    
    logger.info("Outbound call: connecting to stream URL: %s", ws_url)
    
    twiml = _build_stream_twiml(ws_url, media_token=media_token)
    return Response(content=twiml, media_type="application/xml")


@app.post("/call-status")
async def call_status_webhook(request: Request) -> JSONResponse:
    """
    Handle Twilio call status callback.
    This is called when the call status changes (initiated, ringing, answered, completed).
    """
    _require_legacy_twilio_runtime_enabled()
    form_data = await request.form()
    validate_twilio_callback(request, form_data)
    
    call_sid = form_data.get("CallSid", "")
    call_status = form_data.get("CallStatus", "")
    call_duration = form_data.get("CallDuration", "0")
    from .call_lifecycle import UnknownCallStatus, lifecycle_snapshot

    classification_error = None
    try:
        snapshot = lifecycle_snapshot(provider_status=str(call_status))
    except UnknownCallStatus:
        logger.warning("Unknown Twilio call status received: %s", call_status)
        classification_error = "unknown_call_status"
        snapshot = lifecycle_snapshot()
    
    logger.info(
        "Call status update: call_sid=%s status=%s duration=%ss",
        call_sid, call_status, call_duration,
    )
    
    await AppState.get().update_session_lifecycle(
        str(call_sid),
        status=snapshot.status,
        provider_status=snapshot.provider_status,
        outcome_classification=snapshot.outcome_classification,
        failure_class=snapshot.failure_class,
    )

    suite_store = _suite_store()
    if suite_store is not None:
        from .call_validation.store import ScopeError

        with closing(suite_store):
            try:
                suite_store.record_provider_status(
                    str(call_sid), str(call_status),
                    {"duration_seconds": str(call_duration), "classification": snapshot.as_dict()},
                )
            except ScopeError:
                logger.info("Provider status has no bound call in the selected suite run")

    payload = {
        "status": "ok",
        "call_sid": call_sid,
        "call_status": call_status,
        "call_duration": call_duration,
        "classification": snapshot.as_dict(),
    }
    if classification_error:
        payload["classification_error"] = classification_error
    return JSONResponse(payload)


@app.post("/recording-status")
async def recording_status_webhook(request: Request) -> JSONResponse:
    """Accept Twilio recording status callbacks only after signature validation."""
    _require_legacy_twilio_runtime_enabled()
    form_data = await request.form()
    validate_twilio_callback(request, form_data)
    call_sid = form_data.get("CallSid", "")
    recording_sid = form_data.get("RecordingSid", "")
    recording_status = form_data.get("RecordingStatus", "")
    logger.info(
        "Recording status update: call_sid=%s recording_sid=%s status=%s",
        call_sid,
        recording_sid,
        recording_status,
    )
    return JSONResponse(
        {
            "status": "ok",
            "call_sid": call_sid,
            "recording_sid": recording_sid,
            "recording_status": recording_status,
        }
    )


@app.post("/api/outbound-call")
async def initiate_outbound_call(request: Request) -> JSONResponse:
    """
    API endpoint to initiate an outbound call.
    
    Request Body:
        - to_number: Phone number to call (E.164 format)
        - customer_id: Optional customer ID for tracking
        - purpose: Optional call purpose
    """
    require_service_bearer(request)
    _require_legacy_twilio_runtime_enabled()
    if os.getenv("VOICE_AGENT_SUITE_RUN"):
        return JSONResponse(
            {"error": "suite_requires_reserved_cli_attempt"}, status_code=409,
        )
    try:
        data = await request.json()
    except Exception:
        return JSONResponse(
            {"error": "Invalid JSON body"},
            status_code=400,
        )
    
    to_number = data.get("to_number")
    if not to_number:
        return JSONResponse(
            {"error": "to_number is required"},
            status_code=400,
        )
    
    customer_id = data.get("customer_id")
    purpose = data.get("purpose", "general")
    
    # Get callback base URL
    if SETTINGS.app_public_domain:
        scheme = SETTINGS.app_scheme_override or "https"
        callback_base_url = f"{scheme}://{SETTINGS.app_public_domain}"
    else:
        return JSONResponse(
            {"error": "APP_PUBLIC_DOMAIN not configured"},
            status_code=500,
        )
    
    # Initiate call
    from .services.outbound import get_outbound_service
    
    service = get_outbound_service()
    result = service.initiate_call(
        to_number=to_number,
        callback_base_url=callback_base_url,
        customer_id=customer_id,
        call_purpose=purpose,
    )
    
    if result.success:
        return JSONResponse({
            "status": "initiated",
            "call_sid": result.call_sid,
        })
    else:
        return JSONResponse(
            {"error": result.error},
            status_code=500,
        )


# ──────────────────────────────────────────────────────────────────────────────
# WhatsApp Calling Webhooks (Meta Business API)
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/whatsapp/call/webhook")
async def whatsapp_call_webhook_verify(request: Request) -> Response:
    """
    Verify Meta webhook subscription.
    Meta sends a GET request to verify the webhook URL.
    """
    mode = request.query_params.get("hub.mode")
    token = request.query_params.get("hub.verify_token")
    challenge = request.query_params.get("hub.challenge")
    
    if mode == "subscribe" and token == SETTINGS.whatsapp_calling_webhook_verify_token:
        logger.info("WhatsApp calling webhook verified")
        return Response(content=challenge, media_type="text/plain")
    
    logger.warning("WhatsApp webhook verification failed")
    return Response(status_code=403)


@app.post("/whatsapp/call/webhook")
async def whatsapp_call_webhook(request: Request) -> JSONResponse:
    """
    Handle WhatsApp calling webhook events.
    
    Events include:
    - incoming_call: New incoming call
    - call_accepted: Call was accepted
    - call_ended: Call ended
    - ice_candidate: ICE candidate from remote peer
    """
    # Verify signature
    signature = request.headers.get("X-Hub-Signature-256", "")
    body = await request.body()
    
    from .services.meta_calling import MetaCallingClient
    if not MetaCallingClient.verify_webhook_signature(body, signature):
        logger.warning("Invalid webhook signature")
        return JSONResponse({"error": "Invalid signature"}, status_code=403)
    if os.getenv("VOICE_AGENT_SUITE_RUN"):
        return JSONResponse({"error": "transport_outside_call_suite"}, status_code=409)
    
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON"}, status_code=400)
    
    # Process webhook entries
    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            if change.get("field") == "calls":
                await _handle_whatsapp_call_event(change.get("value", {}))
    
    return JSONResponse({"status": "ok"})


async def _handle_whatsapp_call_event(event: Dict[str, Any]) -> None:
    """
    Handle individual WhatsApp call events.
    
    Args:
        event: Call event data from Meta webhook
    """
    event_type = event.get("event_type")
    call_id = event.get("call_id", "")
    from_number = event.get("from", "")
    
    logger.info("WhatsApp call event: type=%s call_id=%s from=%s", 
                event_type, call_id, from_number[:6] + "****" if from_number else "N/A")
    
    if event_type == "incoming_call":
        await _handle_whatsapp_incoming_call(event)
    elif event_type == "call_ended":
        await _handle_whatsapp_call_ended(event)
    elif event_type == "ice_candidate":
        await _handle_whatsapp_ice_candidate(event)


async def _handle_whatsapp_incoming_call(event: Dict[str, Any]) -> None:
    """Handle incoming WhatsApp call."""
    if not SETTINGS.whatsapp_calling_enabled:
        logger.info("WhatsApp calling disabled, ignoring incoming call")
        from .services.meta_calling import get_meta_calling_client
        client = get_meta_calling_client()
        await client.reject_call(event.get("call_id", ""), reason="declined")
        return
    
    call_id = event.get("call_id", "")
    from_number = event.get("from", "")
    sdp_offer = event.get("sdp", "")
    
    if not sdp_offer:
        logger.error("No SDP offer in incoming call event")
        return

    state = AppState.get()
    trace_id = str(uuid.uuid4())
    reserved_session: SessionInfo | None = None
    try:
        reserved_session = await state.add_session(call_id, from_number, trace_id)
    except DuplicateSessionError:
        logger.info("Ignoring duplicate active WhatsApp call webhook: %s", call_id)
        return

    transport = None
    registered_transport = False
    bot_task_started = False
    close_cancelled: asyncio.CancelledError | None = None

    try:
        # Create WebRTC transport
        from .transports.whatsapp_webrtc import (
            WhatsAppWebRTCTransport,
            get_transport,
            register_transport,
            unregister_transport,
        )

        transport = WhatsAppWebRTCTransport(
            call_id=call_id,
            sample_rate=16000,
        )

        # Initialize WebRTC and get SDP answer
        sdp_answer = await transport.initialize(sdp_offer)

        if not sdp_answer:
            logger.error("Failed to create SDP answer for call_id=%s", call_id)
            from .services.meta_calling import get_meta_calling_client

            client = get_meta_calling_client()
            await client.reject_call(call_id, reason="error")
            return

        # Accept the call with SDP answer
        from .services.meta_calling import get_meta_calling_client

        client = get_meta_calling_client()
        result = await client.accept_call(call_id, sdp_answer)

        if not result.success:
            logger.error("Failed to accept call: %s", result.error)
            return

        # Register transport and start bot
        register_transport(call_id, transport)
        registered_transport = True

        # Start the bot pipeline in background
        asyncio.create_task(
            _run_whatsapp_bot(
                transport,
                call_id,
                from_number,
                trace_id=trace_id,
                session_reserved=True,
                reserved_session=reserved_session,
            )
        )
        bot_task_started = True

        logger.info("WhatsApp call accepted: call_id=%s from=%s", call_id, from_number[:6] + "****")
    except asyncio.CancelledError:
        logger.info("WhatsApp incoming handler cancelled: call_id=%s", call_id)
        raise
    finally:
        if not bot_task_started:
            try:
                if transport is not None:
                    try:
                        await _close_whatsapp_transport(transport, call_id)
                    except asyncio.CancelledError as exc:
                        close_cancelled = exc
            finally:
                if registered_transport and get_transport(call_id) is transport:
                    unregister_transport(call_id)
                if reserved_session is not None:
                    await state.remove_session(call_id, expected_session=reserved_session)
        if close_cancelled is not None:
            raise close_cancelled


async def _run_whatsapp_bot(
    transport: Any,
    call_id: str,
    caller_phone: str,
    *,
    trace_id: str | None = None,
    session_reserved: bool = False,
    reserved_session: SessionInfo | None = None,
) -> None:
    """Run the bot pipeline for a WhatsApp call."""
    from .transports.whatsapp_webrtc import get_transport, unregister_transport
    
    state = AppState.get()
    owned_session = reserved_session if session_reserved else None
    close_transport = True
    close_cancelled: asyncio.CancelledError | None = None
    
    try:
        if not session_reserved:
            try:
                owned_session = await state.add_session(
                    call_id,
                    caller_phone,
                    trace_id or str(uuid.uuid4()),
                )
            except DuplicateSessionError:
                logger.warning("Rejecting duplicate active WhatsApp bot session: %s", call_id)
                close_transport = get_transport(call_id) is not transport
                return

        from .bot import run_bot
        
        await run_bot(
            transport=transport,
            caller_phone=caller_phone,
            call_sid=call_id,
            call_type="inbound_support",
            crm_scope=_resolve_runtime_crm_scope(),
        )
    except asyncio.CancelledError:
        logger.info("WhatsApp bot cancelled for call_id=%s", call_id)
        raise
    except Exception as e:
        logger.exception("WhatsApp bot error for call_id=%s: %s", call_id, e)
    finally:
        try:
            if close_transport:
                try:
                    await _close_whatsapp_transport(transport, call_id)
                except asyncio.CancelledError as exc:
                    close_cancelled = exc
        finally:
            if close_transport and get_transport(call_id) is transport:
                unregister_transport(call_id)
            if owned_session is not None:
                ended_session = await state.remove_session(call_id, expected_session=owned_session)
                if ended_session:
                    duration = time.monotonic() - ended_session.start_time
                    logger.info(
                        "WhatsApp call ended: call_id=%s duration=%.1fs",
                        call_id,
                        duration,
                    )
        if close_cancelled is not None:
            raise close_cancelled


async def _close_whatsapp_transport(transport: Any, call_id: str) -> None:
    try:
        await asyncio.wait_for(
            transport.close(),
            timeout=_WHATSAPP_TRANSPORT_CLOSE_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.warning("WhatsApp transport close timed out for call_id=%s", call_id)
    except asyncio.CancelledError:
        logger.info("WhatsApp transport close cancelled for call_id=%s", call_id)
        raise
    except Exception as exc:
        logger.exception("WhatsApp transport close failed for call_id=%s: %s", call_id, exc)


async def _handle_whatsapp_call_ended(event: Dict[str, Any]) -> None:
    """Handle WhatsApp call ended event."""
    call_id = event.get("call_id", "")
    reason = event.get("reason", "unknown")
    
    logger.info("WhatsApp call ended: call_id=%s reason=%s", call_id, reason)
    
    # Close transport if exists
    from .transports.whatsapp_webrtc import get_transport, unregister_transport
    
    transport = get_transport(call_id)
    if transport:
        try:
            await _close_whatsapp_transport(transport, call_id)
        finally:
            if get_transport(call_id) is transport:
                unregister_transport(call_id)


async def _handle_whatsapp_ice_candidate(event: Dict[str, Any]) -> None:
    """Handle ICE candidate from remote peer."""
    call_id = event.get("call_id", "")
    candidate = event.get("candidate", "")
    sdp_mid = event.get("sdpMid", "")
    sdp_mline_index = event.get("sdpMLineIndex", 0)
    
    from .transports.whatsapp_webrtc import get_transport
    
    transport = get_transport(call_id)
    if transport:
        await transport.add_ice_candidate(candidate, sdp_mid, sdp_mline_index)


# ──────────────────────────────────────────────────────────────────────────────
# Startup Events
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Run the FastAPI app with Uvicorn."""
    import uvicorn

    uvicorn.run(
        "voice_agent.app:app",
        host="0.0.0.0",
        port=8000,
        log_level=SETTINGS.log_level.lower(),
    )
