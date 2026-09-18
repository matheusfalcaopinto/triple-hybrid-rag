"""Authenticated web operations backed by the existing durable job store."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.providers import create_web_search_provider
from triple_hybrid_rag.web.fetcher import WebPageFetcher
from triple_hybrid_rag.web_search import build_web_search_policy
from triple_hybrid_rag.workflows import (
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowConflictError,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
)

WEB_WORKFLOW = "web_operation"


@dataclass(frozen=True)
class AuthorizedWebContext:
    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any = None
    runner: LocalDBWorkflowRunner | None = None
    search_factory: Callable[..., Any] = create_web_search_provider
    fetcher_factory: Callable[..., Any] = WebPageFetcher


class WebSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)
    run_id: UUID = Field(default_factory=uuid4)


class WebFetchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    url: str = Field(min_length=1, max_length=8192)
    run_id: UUID = Field(default_factory=uuid4)


def build_web_router(
    authorize: Callable[[Request], AuthorizedWebContext | Awaitable[AuthorizedWebContext]],
) -> APIRouter:
    router = APIRouter(prefix="/v1/web", tags=["web"])

    async def context_for(request: Request) -> AuthorizedWebContext:
        context = authorize(request)
        if inspect.isawaitable(context):
            context = await context
        if not context.tenant_id.strip() or not context.subject_id.strip():
            raise HTTPException(401, "Authenticated tenant and subject are required")
        return context

    async def run(
        body: WebSearchRequest | WebFetchRequest,
        request: Request,
        operation: Literal["search", "fetch"],
    ) -> dict[str, Any]:
        context = await context_for(request)
        _require_enabled(context, operation)
        runner = _runner(context)
        payload = {
            "operation": operation,
            "subject_id": context.subject_id,
            "request": body.model_dump(mode="json", exclude={"run_id"}),
            "configuration_fingerprint": configuration_fingerprint(context.config),
        }
        run_id = str(body.run_id)
        existing = await runner.job_store.get(run_id, tenant_id=context.tenant_id)
        if existing is not None:
            if existing.workflow_name != WEB_WORKFLOW:
                raise _workflow_conflict_http_exception(
                    WorkflowConflictError(
                        reason="job_id_conflict",
                        job_id=existing.job_id,
                        existing_workflow_name=existing.workflow_name,
                        requested_workflow_name=WEB_WORKFLOW,
                    )
                )
            _assert_owned(existing, context)
            if existing.payload != payload:
                raise HTTPException(
                    409, "Web run ID belongs to a different request or configuration"
                )
        try:
            result = await runner.run_workflow(
                WEB_WORKFLOW,
                payload,
                job_id=run_id,
                tenant_id=context.tenant_id,
                handlers={"execute": _handler(context, expected_payload=payload)},
                idempotency_key=f"web:{run_id}",
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        _assert_owned(result.state, context)
        if result.state.payload != payload:
            raise HTTPException(409, "Web run ID belongs to a different request or configuration")
        return _response(result.state)

    @router.post("/search", status_code=201)
    async def search(body: WebSearchRequest, request: Request) -> dict[str, Any]:
        return await run(body, request, "search")

    @router.post("/fetch", status_code=201)
    async def fetch(body: WebFetchRequest, request: Request) -> dict[str, Any]:
        return await run(body, request, "fetch")

    @router.get("/runs/{run_id}")
    async def read_run(run_id: UUID, request: Request) -> dict[str, Any]:
        context = await context_for(request)
        state = await _runner(context).job_store.get(str(run_id), tenant_id=context.tenant_id)
        if state is None:
            raise HTTPException(404, "Web run not found")
        _assert_owned(state, context)
        return _response(state, raise_failure=False)

    @router.post("/runs/{run_id}/resume")
    async def resume(run_id: UUID, request: Request) -> dict[str, Any]:
        context = await context_for(request)
        runner = _runner(context)
        state = await runner.job_store.get(str(run_id), tenant_id=context.tenant_id)
        if state is None:
            raise HTTPException(404, "Web run not found")
        _assert_owned(state, context)
        _require_enabled(context, state.payload.get("operation"))
        if state.payload.get("configuration_fingerprint") != configuration_fingerprint(
            context.config
        ):
            raise HTTPException(409, "Web configuration changed; submit a new run")
        try:
            result = await runner.run_workflow(
                WEB_WORKFLOW,
                state.payload,
                job_id=state.job_id,
                tenant_id=context.tenant_id,
                metadata=state.metadata,
                handlers={"execute": _handler(context, expected_payload=state.payload)},
                resume=True,
            )
        except WorkflowConflictError as exc:
            raise _workflow_conflict_http_exception(exc) from exc
        return _response(result.state)

    return router


def _runner(context: AuthorizedWebContext) -> LocalDBWorkflowRunner:
    if context.runner is not None:
        return context.runner
    if context.pool is None:
        raise HTTPException(503, "Web operations require a durable store")
    return LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(context.pool),
        definitions=[WorkflowDefinition(name=WEB_WORKFLOW, steps=(WorkflowStep("execute"),))],
    )


def _require_enabled(context: AuthorizedWebContext, operation: object) -> None:
    if operation not in {"search", "fetch"}:
        raise HTTPException(422, "Unknown web operation")
    if not getattr(context.config, f"rag_web_{operation}_enabled", False):
        raise HTTPException(403, f"Web {operation} is disabled")


def _assert_owned(state: WorkflowJobState, context: AuthorizedWebContext) -> None:
    if (
        state.workflow_name != WEB_WORKFLOW
        or state.tenant_id != context.tenant_id
        or state.payload.get("subject_id") != context.subject_id
    ):
        raise HTTPException(404, "Web run not found")


def _workflow_conflict_http_exception(exc: WorkflowConflictError) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail={
            "reason": exc.reason,
            "job_id": exc.job_id,
            "workflow_name": exc.existing_workflow_name,
        },
    )


def _handler(
    context: AuthorizedWebContext, *, expected_payload: Mapping[str, Any]
) -> Callable[..., Awaitable[Mapping[str, Any]]]:
    async def execute(state: WorkflowJobState, _step: str) -> Mapping[str, Any]:
        _assert_owned(state, context)
        if state.payload != expected_payload:
            raise ValueError("Web run ID belongs to a different request or configuration")
        operation = state.payload.get("operation")
        _require_enabled(context, operation)
        if state.payload.get("configuration_fingerprint") != configuration_fingerprint(
            context.config
        ):
            raise ValueError("Web execution configuration does not match the original request")
        body = state.payload["request"]
        if not isinstance(body, Mapping):
            raise ValueError("Web request checkpoint is malformed")
        if operation == "search":
            provider = context.search_factory(
                config=context.config,
                tenant_id=context.tenant_id,
                context_id=f"web-api:{state.job_id}",
            )
            try:
                capabilities = getattr(provider, "capabilities", None)
                if getattr(capabilities, "provider_name", None) == "disabled":
                    raise RuntimeError(
                        "dependency_unavailable: no web search provider is configured"
                    )
                async with asyncio.timeout(context.config.rag_runtime_provider_timeout_ms / 1000):
                    results = await provider.search(
                        body["query"], tenant_id=context.tenant_id, top_k=body["top_k"]
                    )
                if any(item.tenant_id != context.tenant_id for item in results):
                    raise ValueError("Web provider returned results for a different tenant")
                if len(results) > body["top_k"]:
                    raise ValueError("Web provider exceeded the requested result limit")
                result_policy = build_web_search_policy(
                    allowed_hosts=_csv_config(context.config.rag_web_search_allowed_hosts),
                    blocked_hosts=_csv_config(context.config.rag_web_search_blocked_hosts),
                    allow_http=context.config.rag_web_search_allow_http,
                )
                for item in results:
                    try:
                        result_policy.validate_result_url(item.url)
                    except ValueError as exc:
                        raise ValueError("Web provider returned a URL rejected by policy") from exc
                    if len(item.snippet) > 100_000 or len(item.title) > 10_000:
                        raise ValueError("Web provider result exceeds the text limit")
                audit = getattr(provider, "last_audit", None)
                output = {
                    "results": [item.to_dict() for item in results],
                    "audit": audit.to_dict() if audit is not None else {},
                }
            finally:
                close = getattr(provider, "close", None)
                if callable(close):
                    closed = close()
                    if inspect.isawaitable(closed):
                        await closed
        else:
            fetcher = context.fetcher_factory(config=context.config)
            async with asyncio.timeout(context.config.rag_web_fetch_timeout_ms / 1000):
                page = await fetcher.fetch(body["url"])
            if not page.success:
                raise ValueError("Web page fetching failed: " + page.fetch_error)
            output = asdict(page)
            # Raw HTML is an intermediate artifact; API consumers use extracted text.
            output.pop("html_content", None)
        return {
            "result": {
                "operation": operation,
                "tenant_id": context.tenant_id,
                "subject_id": context.subject_id,
                **output,
            }
        }

    return execute


def _csv_config(value: object) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _response(state: WorkflowJobState, *, raise_failure: bool = True) -> dict[str, Any]:
    outputs = state.metadata.get("step_outputs", {})
    output = outputs.get("execute", {}) if isinstance(outputs, Mapping) else {}
    response = {
        "run_id": state.job_id,
        "tenant_id": state.tenant_id,
        "status": state.status,
        "result": output.get("result") if isinstance(output, Mapping) else None,
        "error": state.error,
    }
    if raise_failure and state.status == "failed":
        raise HTTPException(503, response)
    return response
