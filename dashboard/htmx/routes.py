"""
HTMX Dashboard Routes — server-rendered partials for Triple-Hybrid-RAG.

Provides a FastAPI APIRouter with Jinja2 templates that renders
search results without full page reloads using htmx.org.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates

_TEMPLATES_DIR = Path(__file__).parent / "templates"
_HTMX_ASSET_PATH = Path(__file__).parent / "static" / "htmx.min.js"
_SEARCH_ASSET_PATH = Path(__file__).parent / "static" / "search.js"

templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

htmx_router = APIRouter(prefix="/htmx", tags=["htmx"])
_HTTP_STATUS_MESSAGES = {
    400: "Bad request",
    401: "Authentication is required",
    403: "Access denied",
    404: "Requested resource was not found",
    429: "Too many requests",
    503: "Service unavailable",
}


@htmx_router.get("/static/htmx.min.js", include_in_schema=False)
async def htmx_script() -> FileResponse:
    """Serve the vendored htmx browser runtime from a same-origin URL."""
    if not _HTMX_ASSET_PATH.is_file():
        raise HTTPException(status_code=404, detail="Local htmx asset is not available.")
    return FileResponse(_HTMX_ASSET_PATH, media_type="application/javascript")


@htmx_router.get("/static/search.js", include_in_schema=False)
async def search_script() -> FileResponse:
    """Serve the local HTMX search glue from a same-origin URL."""
    if not _SEARCH_ASSET_PATH.is_file():
        raise HTTPException(status_code=404, detail="Local htmx search asset is not available.")
    return FileResponse(_SEARCH_ASSET_PATH, media_type="application/javascript")


# ── Honest retrieval adapter ──────────────────────────────────────────────────


def _score_from_contract(scores: dict[str, object], *keys: str) -> float | None:
    for key in keys:
        value = scores.get(key)
        if isinstance(value, int | float):
            return float(value)
    return None


def _result_from_contract(result: dict[str, object]) -> dict[str, object]:
    scores_obj = result.get("scores")
    scores = cast(dict[str, object], scores_obj) if isinstance(scores_obj, dict) else {}
    metadata_obj = result.get("metadata")
    metadata = cast(dict[str, object], metadata_obj) if isinstance(metadata_obj, dict) else {}
    return {
        "chunk_id": str(result.get("chunk_id") or ""),
        "document_id": str(result.get("document_id") or metadata.get("document_id") or ""),
        "parent_id": str(result.get("parent_id") or metadata.get("parent_id") or ""),
        "occurrence_id": str(result.get("occurrence_id") or metadata.get("occurrence_id") or ""),
        "text": str(result.get("text") or ""),
        "channel": str(
            result.get("source_channel") or metadata.get("source_channel") or "retrieval"
        ),
        "lexical_score": _score_from_contract(scores, "lexical", "lexical_score"),
        "semantic_score": _score_from_contract(scores, "semantic", "semantic_score"),
        "graph_score": _score_from_contract(scores, "graph", "graph_score"),
        "final_score": _score_from_contract(scores, "final", "rrf", "final_score", "rrf_score"),
    }


def _request_tenant_id(request: Request) -> str:
    tenant_id = request.headers.get("X-Tenant-ID") or request.query_params.get("tenant_id") or ""
    return tenant_id.strip()


def _is_htmx_request(request: Request) -> bool:
    return request.headers.get("HX-Request", "").lower() == "true"


def _message_from_http_exception(exc: HTTPException) -> str:
    if exc.status_code in {401, 403}:
        message = _HTTP_STATUS_MESSAGES.get(exc.status_code, "Request failed")
        return f"Search request rejected: {message}"

    detail = exc.detail
    if isinstance(detail, str) and detail.strip():
        message = detail.strip()
    elif isinstance(detail, dict):
        candidate = detail.get("message") or detail.get("reason") or detail.get("detail")
        message = str(candidate).strip() if candidate else ""
    else:
        message = ""
    if not message:
        message = _HTTP_STATUS_MESSAGES.get(exc.status_code, "Request failed")
    return f"Search request rejected: {message}"


async def _retrieve_results(
    request: Request, query: str, tenant_id: str
) -> tuple[list[dict[str, object]], str | None, int]:
    if not query:
        return [], None, 200
    if not tenant_id:
        return [], "Tenant is required before running HTMX search.", 400

    try:
        backend_main = sys.modules.get("dashboard.backend.main")
        if backend_main is None:
            return [], "Search backend unavailable.", 503

        retrieval_request = backend_main.DashboardRetrievalRequest(
            query=query,
            tenant_id=tenant_id,
            top_k=5,
            explain=True,
        )
        body = await backend_main._run_canonical_query(
            retrieval_request,
            request,
            await backend_main.get_optional_db_pool(request),
        )
    except HTTPException as exc:
        return [], _message_from_http_exception(exc), exc.status_code
    except Exception as exc:
        del exc
        return [], "Search backend unavailable.", 503

    raw_results = body.get("search_results") if isinstance(body, dict) else None
    if not isinstance(raw_results, list):
        return [], "Search backend returned no usable result payload.", 502

    results = [
        _result_from_contract(cast(dict[str, object], result))
        for result in raw_results
        if isinstance(result, dict) and result.get("text")
    ]
    if results:
        return results, None, 200

    metadata = body.get("metadata") if isinstance(body, dict) else {}
    warnings = metadata.get("warnings") if isinstance(metadata, dict) else None
    if warnings:
        return [], "Search ran in degraded mode and returned no results.", 200
    if body.get("answer_status") == "retrieval_only" or body.get("generation_status") == "not_run":
        return [], "Search backend is available but returned no retrieval results.", 200
    return [], None, 200


# ── Routes ─────────────────────────────────────────────────────────────────


@htmx_router.get("/", response_class=HTMLResponse)
async def search_page(request: Request) -> HTMLResponse:
    """Render the search page (full page load)."""
    return templates.TemplateResponse(
        request=request,
        name="search.html",
        context={"query": "", "results": [], "tenant_id": _request_tenant_id(request)},
    )


@htmx_router.get("/search", response_class=HTMLResponse)
async def search_partial(
    request: Request,
    q: str = Query(default="", description="Search query string"),
) -> HTMLResponse:
    """Return the search results partial (HTMX target).

    When accessed via HTMX (hx-get), only the results div content is returned.
    When accessed directly, the full page with results is rendered.
    """
    query = q.strip()
    tenant_id = _request_tenant_id(request)
    results, status_message, status_code = (
        await _retrieve_results(request, query, tenant_id) if query else ([], None, 200)
    )

    template_name = "results.html" if _is_htmx_request(request) else "search.html"
    return templates.TemplateResponse(
        request=request,
        name=template_name,
        context={
            "query": query,
            "results": results,
            "status_message": status_message,
            "tenant_id": tenant_id,
        },
        status_code=status_code,
    )
