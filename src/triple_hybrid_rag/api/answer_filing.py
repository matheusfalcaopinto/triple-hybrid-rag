"""Authenticated Answer-to-Corpus API router.

Backend code mounts this router with an authorization callback that resolves the
caller tenant, subject, effective config, and optional tenant-scoped pool. Request
bodies never decide tenant or subject ownership.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.answer_to_corpus import AnswerToCorpus, CorpusEntry


class AnswerCorpusProtocol(Protocol):
    async def ingest_answer(
        self,
        answer_text: str,
        confidence: float,
        sources: Sequence[str] | None = None,
        metadata: dict[str, str] | None = None,
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> str: ...

    async def search_corpus(
        self,
        query: str,
        limit: int = 10,
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
    ) -> list[CorpusEntry]: ...

    async def load_durable_entries(
        self,
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
        include_deleted: bool = False,
    ) -> list[CorpusEntry]: ...

    async def delete_entry(
        self,
        entry_id: str,
        *,
        tenant_id: str | None = None,
        subject_id: str | None = None,
    ) -> bool: ...


@dataclass(frozen=True)
class AuthorizedAnswerFilingContext:
    """Server-resolved answer filing context."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    corpus: AnswerCorpusProtocol | None = None
    filing_allowed: bool = True


AuthorizeAnswerFilingRequest = Callable[
    [Request], AuthorizedAnswerFilingContext | Awaitable[AuthorizedAnswerFilingContext]
]
AnswerCorpusFactory = Callable[..., AnswerCorpusProtocol]


class AnswerFilingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer_text: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)
    idempotency_key: str | None = None

    @field_validator("sources")
    @classmethod
    def _source_ids_must_be_non_empty(cls, value: list[str]) -> list[str]:
        for source in value:
            if not source.strip():
                raise ValueError("sources must not contain empty values")
        return value

    @field_validator("idempotency_key")
    @classmethod
    def _idempotency_key_must_be_non_empty(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("idempotency_key must be non-empty when provided")
        return value


class AnswerCorpusSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    top_k: int = Field(default=10, ge=1, le=100)


def build_answer_filing_router(
    authorize_request: AuthorizeAnswerFilingRequest | None = None,
    *,
    corpus_factory: AnswerCorpusFactory = AnswerToCorpus,
) -> APIRouter:
    """Build the public ``/v1/answer-corpus`` router with injected authorization."""

    api = APIRouter(prefix="/v1/answer-corpus", tags=["answer-corpus"])

    async def context_dependency(request: Request) -> AuthorizedAnswerFilingContext:
        callback = authorize_request or getattr(
            request.app.state, "answer_filing_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Answer filing API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedAnswerFilingContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Answer filing authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    @api.post("", status_code=status.HTTP_201_CREATED)
    async def file_answer_endpoint(body: AnswerFilingRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_filing_enabled(context)
        corpus = _corpus_for_context(context, corpus_factory)
        try:
            entry_id = await corpus.ingest_answer(
                body.answer_text,
                confidence=body.confidence,
                sources=body.sources,
                metadata=dict(body.metadata),
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                idempotency_key=body.idempotency_key,
            )
            entries = await corpus.load_durable_entries(
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                include_deleted=True,
            )
            entry = next((item for item in entries if item.entry_id == entry_id), None)
            return _response(context, entry_id=entry_id, entry=entry)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    @api.post("/search")
    async def search_answers_endpoint(
        body: AnswerCorpusSearchRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_filing_enabled(context)
        corpus = _corpus_for_context(context, corpus_factory)
        try:
            entries = await corpus.search_corpus(
                body.query,
                limit=body.top_k,
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
            )
            return _response(context, entries=entries)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    @api.get("/export")
    async def export_answers_endpoint(
        request: Request, include_deleted: bool = False
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_filing_enabled(context)
        corpus = _corpus_for_context(context, corpus_factory)
        try:
            entries = await corpus.load_durable_entries(
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                include_deleted=include_deleted,
            )
            return _response(context, entries=entries)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    @api.delete("/{entry_id}")
    async def delete_answer_endpoint(entry_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_filing_enabled(context)
        corpus = _corpus_for_context(context, corpus_factory)
        try:
            deleted = await corpus.delete_entry(
                entry_id,
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
            )
            return _response(context, deleted=deleted)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise _dependency_error(exc) from exc

    return api


router = build_answer_filing_router()


def _validate_context(context: AuthorizedAnswerFilingContext) -> None:
    if not context.tenant_id.strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Subject is required")


def _ensure_filing_enabled(context: AuthorizedAnswerFilingContext) -> None:
    if not context.filing_allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Answer filing is not allowed for this subject",
        )
    if not bool(getattr(context.config, "rag_answer_corpus_enabled", False)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Answer corpus API is disabled",
        )


def _corpus_for_context(
    context: AuthorizedAnswerFilingContext,
    corpus_factory: AnswerCorpusFactory,
) -> AnswerCorpusProtocol:
    if context.corpus is not None:
        return context.corpus
    if context.pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Answer filing API requires a durable pool or injected corpus",
        )
    try:
        return corpus_factory(
            config=context.config,
            pool=context.pool,
            tenant_id=context.tenant_id,
            subject_id=context.subject_id,
        )
    except Exception as exc:
        raise _dependency_error(exc) from exc


def _response(context: AuthorizedAnswerFilingContext, **payload: Any) -> dict[str, Any]:
    response: dict[str, Any] = {
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        "enabled": bool(getattr(context.config, "rag_answer_corpus_enabled", False)),
    }
    for key, value in payload.items():
        if isinstance(value, CorpusEntry):
            response[key] = _entry_to_payload(value)
        elif isinstance(value, list):
            response[key] = [
                _entry_to_payload(item) if isinstance(item, CorpusEntry) else item for item in value
            ]
        elif value is not None:
            response[key] = value
    return response


def _entry_to_payload(entry: CorpusEntry) -> dict[str, Any]:
    return {
        "entry_id": entry.entry_id,
        "answer_text": entry.answer_text,
        "confidence": entry.confidence,
        "sources": list(entry.sources),
        "metadata": dict(entry.metadata),
        "timestamp": entry.timestamp,
        "tenant_id": entry.tenant_id,
        "subject_id": entry.subject_id,
        "status": entry.status,
    }


def _dependency_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
