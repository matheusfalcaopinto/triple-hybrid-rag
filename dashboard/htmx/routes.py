"""
HTMX Dashboard Routes — server-rendered partials for Triple-Hybrid-RAG.

Provides a FastAPI APIRouter with Jinja2 templates that renders
search results without full page reloads using htmx.org.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import cast

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

_TEMPLATES_DIR = Path(__file__).parent / "templates"

templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

htmx_router = APIRouter(prefix="/htmx", tags=["htmx"])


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
        "text": str(result.get("text") or ""),
        "channel": str(result.get("source_channel") or metadata.get("source_channel") or "retrieval"),
        "lexical_score": _score_from_contract(scores, "lexical", "lexical_score"),
        "semantic_score": _score_from_contract(scores, "semantic", "semantic_score"),
        "graph_score": _score_from_contract(scores, "graph", "graph_score"),
        "final_score": _score_from_contract(scores, "final", "rrf", "final_score", "rrf_score"),
    }


async def _retrieve_results(request: Request, query: str) -> tuple[list[dict[str, object]], str | None]:
    if not query:
        return [], None

    try:
        backend_main = sys.modules.get("dashboard.backend.main")
        if backend_main is None:
            return [], "Search backend unavailable: dashboard backend module is not loaded."

        tenant_id = request.headers.get("X-Tenant-ID") or request.query_params.get("tenant_id") or "default"
        retrieval_request = backend_main.DashboardRetrievalRequest(
            query=query,
            tenant_id=tenant_id,
            top_k=5,
            explain=True,
        )
        body = await backend_main._run_canonical_query(
            retrieval_request,
            request,
            await backend_main.get_optional_db_pool(),
        )
    except Exception as exc:
        return [], f"Search backend unavailable: {exc}"

    raw_results = body.get("search_results") if isinstance(body, dict) else None
    if not isinstance(raw_results, list):
        return [], "Search backend returned no usable result payload."

    results = [
        _result_from_contract(cast(dict[str, object], result))
        for result in raw_results
        if isinstance(result, dict) and result.get("text")
    ]
    if results:
        return results, None

    metadata = body.get("metadata") if isinstance(body, dict) else {}
    warnings = metadata.get("warnings") if isinstance(metadata, dict) else None
    if warnings:
        return [], "Search ran in degraded mode and returned no results."
    if body.get("answer_status") == "retrieval_only" or body.get("generation_status") == "not_run":
        return [], "Search backend is available but returned no retrieval results."
    return [], None


# ── Routes ─────────────────────────────────────────────────────────────────


@htmx_router.get("/", response_class=HTMLResponse)
async def search_page(request: Request) -> HTMLResponse:
    """Render the search page (full page load)."""
    return templates.TemplateResponse(
        "search.html",
        {"request": request, "query": "", "results": []},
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
    results, status_message = await _retrieve_results(request, query) if query else ([], None)

    return templates.TemplateResponse(
        "search.html",
        {
            "request": request,
            "query": query,
            "results": results,
            "status_message": status_message,
        },
    )
