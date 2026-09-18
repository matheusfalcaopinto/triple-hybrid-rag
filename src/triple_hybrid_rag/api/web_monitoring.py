"""Changedetection.io monitoring API backed by durable local workflow state."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.feed_coordinator import (
    AuditFeedStateRepository,
    FeedStateRepository,
)
from triple_hybrid_rag.web.institutional_monitor import (
    ChangedetectionPollResult,
    ChangedetectionWatch,
    InstitutionalMonitor,
    build_institutional_monitor,
)
from triple_hybrid_rag.web.safe_http import normalize_fetch_url
from triple_hybrid_rag.workflows import (
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowConflictError,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
    workflow_state_from_row,
)

WEB_MONITORING_WORKFLOW = "web_monitoring_changedetection"
_CHANGED_SOURCE = "changedetection"


@dataclass(frozen=True)
class ChangedetectionProfile:
    """Server-side changedetection.io profile with write-only credentials."""

    profile_id: str
    base_url: str
    api_key: str = ""
    allowed_netlocs: tuple[str, ...] = ()


ProfileResolver = Callable[[str, Any], Any]
MonitorFactory = Callable[..., InstitutionalMonitor]
AuthorizeMonitoring = Callable[[Request], Any]


@dataclass(frozen=True)
class AuthorizedWebMonitoringContext:
    """Server-resolved auth/config context for changedetection operations."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any = None
    runner: LocalDBWorkflowRunner | None = None
    state_repository: FeedStateRepository | None = None
    monitor_factory: MonitorFactory = build_institutional_monitor
    changedetection_profiles: Mapping[str, ChangedetectionProfile | Mapping[str, Any]] | None = None
    profile_resolver: ProfileResolver | None = None
    allowed_netlocs: tuple[str, ...] = ()


class ChangedetectionRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    base_url: str | None = Field(default=None, min_length=1, max_length=8192)
    profile_id: str | None = Field(default=None, min_length=1, max_length=128)
    limit: int = Field(default=100, ge=1, le=500)
    run_id: UUID = Field(default_factory=uuid4)

    @model_validator(mode="after")
    def require_base_url_or_profile(self) -> ChangedetectionRunRequest:
        if bool(self.base_url) == bool(self.profile_id):
            raise ValueError("Exactly one of base_url or profile_id is required")
        return self


def configured_changedetection_profiles(
    config: RAGConfig, *, tenant_id: str
) -> dict[str, ChangedetectionProfile]:
    """Expose only the selected tenant's operator-provisioned profiles."""

    return {
        profile_id: ChangedetectionProfile(
            profile_id=profile_id,
            base_url=profile.base_url,
            api_key=profile.api_key,
            allowed_netlocs=(urlsplit(profile.base_url).netloc,)
            if profile.allow_private_endpoint
            else (),
        )
        for profile_id, profile in config.rag_changedetection_profiles_secret.items()
        if profile.tenant_id == tenant_id
    }


async def build_context(
    authorize: AuthorizeMonitoring, request: Request
) -> AuthorizedWebMonitoringContext:
    context = authorize(request)
    if inspect.isawaitable(context):
        context = await context
    context = cast(AuthorizedWebMonitoringContext, context)
    if not context.tenant_id.strip() or not context.subject_id.strip():
        raise HTTPException(401, "Authenticated tenant and subject are required")
    return context


def build_web_monitoring_router(authorize: AuthorizeMonitoring) -> APIRouter:
    """Build changedetection.io monitoring routes."""

    router = APIRouter(
        prefix="/v1/web/monitoring/changedetection",
        tags=["web", "monitoring", "changedetection"],
    )

    @router.get("/status")
    async def status(request: Request) -> dict[str, Any]:
        context = await build_context(authorize, request)
        profiles = context.changedetection_profiles or {}
        return {
            "tenant_id": context.tenant_id,
            "enabled": bool(getattr(context.config, "rag_institutional_monitor_enabled", False)),
            "workflow": WEB_MONITORING_WORKFLOW,
            "check_interval_seconds": int(
                getattr(context.config, "rag_institutional_monitor_check_interval_seconds", 3600)
                or 3600
            ),
            "webhook_configured": bool(
                getattr(context.config, "rag_institutional_monitor_webhook_url", "")
            ),
            "profiles": sorted(str(key) for key in profiles),
        }

    @router.post("", status_code=201)
    async def create(raw_body: dict[str, Any], request: Request) -> dict[str, Any]:
        body = _parse_run_request(raw_body)
        context = await build_context(authorize, request)
        _require_enabled(context)
        runner = _runner(context)
        target = await _target_for_request(context, body)
        payload = _payload(context, body, target=target)
        run_id = str(body.run_id)
        existing = await runner.job_store.get(run_id, tenant_id=context.tenant_id)
        if existing is not None:
            if existing.workflow_name != WEB_MONITORING_WORKFLOW:
                raise _workflow_conflict_http_exception(
                    WorkflowConflictError(
                        reason="job_id_conflict",
                        job_id=existing.job_id,
                        existing_workflow_name=existing.workflow_name,
                        requested_workflow_name=WEB_MONITORING_WORKFLOW,
                    )
                )
            _assert_owned(existing, context)
            if existing.payload != payload:
                raise HTTPException(409, "Changedetection run ID belongs to another request")
        try:
            result = await runner.run_workflow(
                WEB_MONITORING_WORKFLOW,
                payload,
                job_id=run_id,
                tenant_id=context.tenant_id,
                handlers={"poll": _handler(context, expected_payload=payload, target=target)},
                idempotency_key=f"changedetection:{run_id}",
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        _assert_owned(result.state, context)
        if result.state.payload != payload:
            raise HTTPException(409, "Changedetection run ID belongs to another request")
        return _response(result.state)

    @router.get("")
    async def list_runs(
        request: Request, limit: int = Query(default=50, ge=1, le=200)
    ) -> dict[str, Any]:
        context = await build_context(authorize, request)
        states = await _list_states(context, limit=limit)
        return {
            "tenant_id": context.tenant_id,
            "runs": [_response(state, raise_failure=False) for state in states],
        }

    @router.get("/{run_id}")
    async def read(run_id: UUID, request: Request) -> dict[str, Any]:
        context = await build_context(authorize, request)
        state = await _runner(context).job_store.get(str(run_id), tenant_id=context.tenant_id)
        if state is None:
            raise HTTPException(404, "Changedetection run not found")
        _assert_owned(state, context)
        return _response(state, raise_failure=False)

    @router.post("/{run_id}/resume")
    async def resume(run_id: UUID, request: Request) -> dict[str, Any]:
        context = await build_context(authorize, request)
        _require_enabled(context)
        runner = _runner(context)
        state = await runner.job_store.get(str(run_id), tenant_id=context.tenant_id)
        if state is None:
            raise HTTPException(404, "Changedetection run not found")
        _assert_owned(state, context)
        if state.payload.get("configuration_fingerprint") != configuration_fingerprint(
            context.config
        ):
            raise HTTPException(409, "Changedetection configuration changed; submit a new run")
        saved_request = dict(state.payload.get("request", {}))
        if saved_request.get("profile_id"):
            saved_request.pop("base_url", None)
        body = _parse_run_request({**saved_request, "run_id": str(run_id)})
        target = await _target_for_request(context, body)
        payload = _payload(context, body, target=target)
        if state.payload != payload:
            raise HTTPException(409, "Changedetection profile changed; submit a new run")
        try:
            result = await runner.run_workflow(
                WEB_MONITORING_WORKFLOW,
                payload,
                job_id=state.job_id,
                tenant_id=context.tenant_id,
                metadata=state.metadata,
                handlers={"poll": _handler(context, expected_payload=payload, target=target)},
                resume=True,
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        return _response(result.state)

    return router


def _runner(context: AuthorizedWebMonitoringContext) -> LocalDBWorkflowRunner:
    if context.runner is not None:
        return context.runner
    if context.pool is None:
        raise HTTPException(503, "Changedetection monitoring requires a durable store")
    return LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(context.pool),
        definitions=[WorkflowDefinition(WEB_MONITORING_WORKFLOW, (WorkflowStep("poll"),))],
    )


def _state_repository(context: AuthorizedWebMonitoringContext) -> FeedStateRepository | None:
    if context.state_repository is not None:
        return context.state_repository
    if context.pool is not None:
        return AuditFeedStateRepository(context.pool)
    return None


def _require_enabled(context: AuthorizedWebMonitoringContext) -> None:
    if not getattr(context.config, "rag_institutional_monitor_enabled", False):
        raise HTTPException(403, "Institutional monitoring is disabled")


def _assert_owned(state: WorkflowJobState, context: AuthorizedWebMonitoringContext) -> None:
    if (
        state.workflow_name != WEB_MONITORING_WORKFLOW
        or state.tenant_id != context.tenant_id
        or state.payload.get("subject_id") != context.subject_id
    ):
        raise HTTPException(404, "Changedetection run not found")


def _workflow_conflict_http_exception(exc: WorkflowConflictError) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail={
            "reason": exc.reason,
            "job_id": exc.job_id,
            "workflow_name": exc.existing_workflow_name,
        },
    )


@dataclass(frozen=True)
class _Target:
    base_url: str
    profile_id: str | None
    api_key: str
    allowed_netlocs: tuple[str, ...]


_CLIENT_CREDENTIAL_FIELDS = frozenset({"api_key", "token", "password", "secret"})


def _parse_run_request(raw_body: Mapping[str, Any]) -> ChangedetectionRunRequest:
    forbidden = {str(key).lower() for key in raw_body}.intersection(_CLIENT_CREDENTIAL_FIELDS)
    if forbidden:
        raise HTTPException(422, "Changedetection credentials must be configured server-side")
    try:
        return ChangedetectionRunRequest.model_validate(dict(raw_body))
    except ValidationError as exc:
        messages = [str(error.get("msg") or "invalid request") for error in exc.errors()]
        detail = "; ".join(_safe_error(message) for message in messages) or "invalid request"
        raise HTTPException(422, detail) from exc


async def _target_for_request(
    context: AuthorizedWebMonitoringContext, body: ChangedetectionRunRequest
) -> _Target:
    profile: ChangedetectionProfile | None = None
    if body.profile_id:
        profile = await _resolve_profile(context, body.profile_id)
        if profile is None:
            raise HTTPException(404, "Changedetection profile not found")
    raw_base_url = profile.base_url if profile is not None else str(body.base_url or "")
    allowed_netlocs = tuple(context.allowed_netlocs) + tuple(
        profile.allowed_netlocs if profile else ()
    )
    try:
        base_url = normalize_fetch_url(raw_base_url, allowed_netlocs=allowed_netlocs)
    except ValueError as exc:
        raise HTTPException(422, _safe_error(str(exc))) from exc
    return _Target(
        base_url=base_url,
        profile_id=profile.profile_id if profile is not None else body.profile_id,
        api_key=profile.api_key if profile is not None else "",
        allowed_netlocs=allowed_netlocs,
    )


async def _resolve_profile(
    context: AuthorizedWebMonitoringContext, profile_id: str
) -> ChangedetectionProfile | None:
    if context.profile_resolver is not None:
        resolved = context.profile_resolver(profile_id, context)
        if inspect.isawaitable(resolved):
            resolved = await resolved
    else:
        resolved = (context.changedetection_profiles or {}).get(profile_id)
    if resolved is None:
        return None
    if isinstance(resolved, ChangedetectionProfile):
        return resolved
    payload = dict(resolved)
    return ChangedetectionProfile(
        profile_id=str(payload.get("profile_id") or profile_id),
        base_url=str(payload.get("base_url") or ""),
        api_key=str(payload.get("api_key") or ""),
        allowed_netlocs=tuple(str(item) for item in payload.get("allowed_netlocs", ()) or ()),
    )


def _payload(
    context: AuthorizedWebMonitoringContext, body: ChangedetectionRunRequest, *, target: _Target
) -> dict[str, Any]:
    return {
        "operation": "changedetection_poll",
        "subject_id": context.subject_id,
        "request": {
            "base_url": target.base_url,
            "profile_id": target.profile_id,
            "limit": body.limit,
        },
        "configuration_fingerprint": configuration_fingerprint(context.config),
    }


def _handler(
    context: AuthorizedWebMonitoringContext, *, expected_payload: Mapping[str, Any], target: _Target
) -> Callable[..., Awaitable[Mapping[str, Any]]]:
    async def poll(state: WorkflowJobState, _step: str) -> Mapping[str, Any]:
        _assert_owned(state, context)
        _require_enabled(context)
        if state.payload != expected_payload:
            raise ValueError("Changedetection run ID belongs to another request")
        if state.payload.get("configuration_fingerprint") != configuration_fingerprint(
            context.config
        ):
            raise ValueError("Changedetection configuration changed; submit a new run")
        monitor = context.monitor_factory(
            config=context.config,
            state_repository=_state_repository(context),
            pool=context.pool,
            tenant_id=context.tenant_id,
            allowed_netlocs=target.allowed_netlocs,
        )
        try:
            result = await monitor.poll_changedetection(
                base_url=target.base_url,
                api_key=target.api_key,
                tenant_id=context.tenant_id,
                limit=int(state.payload["request"].get("limit", 100)),
            )
        finally:
            close = getattr(monitor, "close", None)
            if callable(close):
                closed = close()
                if inspect.isawaitable(closed):
                    await closed
        if result.status != "success":
            raise RuntimeError(_safe_error(result.error or result.status))
        return {"result": _result_payload(context, result, target=target)}

    return poll


def _result_payload(
    context: AuthorizedWebMonitoringContext, result: ChangedetectionPollResult, *, target: _Target
) -> dict[str, Any]:
    return {
        "source": _CHANGED_SOURCE,
        "operation": "changedetection_poll",
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        "base_url": target.base_url,
        "profile_id": target.profile_id,
        "status": result.status,
        "accepted": result.accepted,
        "duplicate": result.duplicate,
        "failed": result.failed,
        "cursor": result.cursor,
        "watches": [_watch_payload(watch) for watch in result.watches],
    }


def _watch_payload(watch: ChangedetectionWatch) -> dict[str, Any]:
    return {
        "watch_id": watch.watch_id,
        "url": watch.url,
        "title": watch.title,
        "last_changed": watch.last_changed,
        "last_checked": watch.last_checked,
        "content_hash": watch.content_hash,
    }


def _response(state: WorkflowJobState, *, raise_failure: bool = True) -> dict[str, Any]:
    outputs = state.metadata.get("step_outputs", {})
    output = outputs.get("poll", {}) if isinstance(outputs, Mapping) else {}
    response = {
        "run_id": state.job_id,
        "tenant_id": state.tenant_id,
        "status": state.status,
        "result": output.get("result") if isinstance(output, Mapping) else None,
        "error": _safe_error(state.error or "") if state.error else None,
    }
    if raise_failure and state.status == "failed":
        raise HTTPException(503, response)
    return response


async def _list_states(
    context: AuthorizedWebMonitoringContext, *, limit: int
) -> list[WorkflowJobState]:
    store = _runner(context).job_store
    list_by_workflow = getattr(store, "list_by_workflow", None)
    if callable(list_by_workflow):
        states = list_by_workflow(
            tenant_id=context.tenant_id,
            workflow_name=WEB_MONITORING_WORKFLOW,
            limit=limit,
        )
        if inspect.isawaitable(states):
            states = await states
        return [state for state in states if _state_visible(state, context)][:limit]
    if context.pool is None:
        return []
    return await _list_states_from_pool(context, limit=limit)


async def _list_states_from_pool(
    context: AuthorizedWebMonitoringContext, *, limit: int
) -> list[WorkflowJobState]:
    pool = (
        context.pool.for_tenant(context.tenant_id)
        if hasattr(context.pool, "for_tenant")
        else context.pool
    )
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT job_id, tenant_id, workflow_name, status, active_step,
                   completed_steps, payload, metadata, attempts, error, max_attempts,
                   idempotency_key, lease_owner, lease_expires_at,
                   last_heartbeat_at, checkpoint_version
            FROM rag_workflow_jobs
            WHERE tenant_id = $1
              AND workflow_name = $2
              AND payload->>'subject_id' = $3
            ORDER BY updated_at DESC
            LIMIT $4
            """,
            context.tenant_id,
            WEB_MONITORING_WORKFLOW,
            context.subject_id,
            limit,
        )
    return [workflow_state_from_row(row) for row in rows]


def _state_visible(state: object, context: AuthorizedWebMonitoringContext) -> bool:
    return (
        isinstance(state, WorkflowJobState)
        and state.workflow_name == WEB_MONITORING_WORKFLOW
        and state.tenant_id == context.tenant_id
        and state.payload.get("subject_id") == context.subject_id
    )


def _safe_error(value: str) -> str:
    text = str(value or "")
    lowered = text.lower()
    for token in ("sk-", "secret", "token", "password", "api_key"):
        if token in lowered:
            return "redacted_error"
    return text


__all__ = [
    "AuthorizedWebMonitoringContext",
    "ChangedetectionProfile",
    "ChangedetectionRunRequest",
    "WEB_MONITORING_WORKFLOW",
    "build_web_monitoring_router",
    "configured_changedetection_profiles",
]
