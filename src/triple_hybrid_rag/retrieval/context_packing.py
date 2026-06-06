"""Metadata-preserving context packing for retrieval candidates."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from triple_hybrid_rag.types import SearchResult


@dataclass(frozen=True)
class ContextPackingBudget:
    """Hard limits applied while packing context candidates."""

    max_tokens: int = 1200
    max_candidates: int = 8
    near_clone_threshold: float = 0.9


@dataclass(frozen=True)
class ContextCandidate:
    """Candidate context unit with provenance metadata."""

    text: str
    score: float = 0.0
    citation_label: str | None = None
    evidence_id: str | None = None
    document_id: str | None = None
    chunk_id: str | None = None
    page: int | None = None
    span_start: int | None = None
    span_end: int | None = None
    heading_path: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PackedContextItem:
    """Packed context item that preserves evidence and source-span metadata."""

    text: str
    token_count: int
    citation_label: str | None
    evidence_id: str | None
    document_id: str | None
    chunk_id: str | None
    page: int | None
    span_start: int | None
    span_end: int | None
    heading_path: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible packed item."""

        return {
            "text": self.text,
            "token_count": self.token_count,
            "citation_label": self.citation_label,
            "evidence_id": self.evidence_id,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "page": self.page,
            "span_start": self.span_start,
            "span_end": self.span_end,
            "heading_path": list(self.heading_path),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PackedContext:
    """Result of context packing."""

    items: list[PackedContextItem]
    text: str
    token_count: int
    candidate_count: int
    omitted_count: int

    @property
    def evidence_ids(self) -> list[str]:
        """Return evidence ids that survived packing."""

        return [item.evidence_id for item in self.items if item.evidence_id]


class ContextPacker:
    """Pack retrieval candidates under token/candidate budgets without losing provenance."""

    def __init__(self, budget: ContextPackingBudget | None = None) -> None:
        """Initialize the context packer."""

        self.budget = budget or ContextPackingBudget()

    def pack(
        self, candidates: Sequence[ContextCandidate | SearchResult | Mapping[str, Any]]
    ) -> PackedContext:
        """Deduplicate and pack context candidates.

        Args:
            candidates: Candidate objects, retrieval results, or mapping payloads.

        Returns:
            Packed context with provenance metadata preserved for every retained item.
        """

        normalized = [self._coerce_candidate(candidate) for candidate in candidates]
        ranked = sorted(normalized, key=lambda candidate: candidate.score, reverse=True)
        items: list[PackedContextItem] = []
        fingerprints: list[set[str]] = []
        total_tokens = 0
        omitted = 0
        for candidate in ranked:
            tokens = _estimate_tokens(candidate.text)
            if tokens <= 0:
                omitted += 1
                continue
            fingerprint = _fingerprint(candidate.text)
            if any(
                _jaccard(fingerprint, existing) >= self.budget.near_clone_threshold
                for existing in fingerprints
            ):
                omitted += 1
                continue
            if (
                len(items) >= self.budget.max_candidates
                or total_tokens + tokens > self.budget.max_tokens
            ):
                omitted += 1
                continue
            item = PackedContextItem(
                text=candidate.text,
                token_count=tokens,
                citation_label=candidate.citation_label,
                evidence_id=candidate.evidence_id,
                document_id=candidate.document_id,
                chunk_id=candidate.chunk_id,
                page=candidate.page,
                span_start=candidate.span_start,
                span_end=candidate.span_end,
                heading_path=candidate.heading_path,
                metadata=dict(candidate.metadata),
            )
            items.append(item)
            fingerprints.append(fingerprint)
            total_tokens += tokens
        return PackedContext(
            items=items,
            text="\n\n".join(_format_item(item) for item in items),
            token_count=total_tokens,
            candidate_count=len(normalized),
            omitted_count=omitted,
        )

    def _coerce_candidate(
        self, candidate: ContextCandidate | SearchResult | Mapping[str, Any]
    ) -> ContextCandidate:
        if isinstance(candidate, ContextCandidate):
            return candidate
        if isinstance(candidate, SearchResult):
            metadata = dict(candidate.metadata)
            return ContextCandidate(
                text=candidate.text,
                score=float(
                    candidate.final_score or candidate.rerank_score or candidate.rrf_score or 0.0
                ),
                citation_label=_optional_str(metadata.get("citation_label")),
                evidence_id=_optional_str(metadata.get("evidence_id")),
                document_id=str(candidate.document_id),
                chunk_id=str(candidate.chunk_id),
                page=candidate.page,
                span_start=_optional_int(
                    metadata.get("char_start") or metadata.get("start_char_offset")
                ),
                span_end=_optional_int(metadata.get("char_end") or metadata.get("end_char_offset")),
                heading_path=_heading_path(metadata),
                metadata=metadata,
            )
        metadata = dict(candidate.get("metadata") or {})
        return ContextCandidate(
            text=str(candidate.get("text") or ""),
            score=float(candidate.get("score") or 0.0),
            citation_label=_optional_str(
                candidate.get("citation_label") or metadata.get("citation_label")
            ),
            evidence_id=_optional_str(candidate.get("evidence_id") or metadata.get("evidence_id")),
            document_id=_optional_str(candidate.get("document_id") or metadata.get("document_id")),
            chunk_id=_optional_str(candidate.get("chunk_id") or metadata.get("chunk_id")),
            page=_optional_int(candidate.get("page") or metadata.get("page")),
            span_start=_optional_int(candidate.get("span_start") or metadata.get("char_start")),
            span_end=_optional_int(candidate.get("span_end") or metadata.get("char_end")),
            heading_path=_heading_path({**metadata, "heading_path": candidate.get("heading_path")}),
            metadata=metadata,
        )


def _format_item(item: PackedContextItem) -> str:
    heading = " > ".join(item.heading_path)
    label = item.citation_label or item.evidence_id or "uncited"
    prefix = f"{label}"
    if heading:
        prefix = f"{prefix} | {heading}"
    return f"{prefix}\n{item.text}"


def _heading_path(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    value = (
        metadata.get("heading_path") or metadata.get("headings") or metadata.get("section_heading")
    )
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(str(item) for item in value if str(item))
    return ()


def _fingerprint(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / max(len(left | right), 1)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split())) if text.strip() else 0


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


__all__ = [
    "ContextCandidate",
    "ContextPacker",
    "ContextPackingBudget",
    "PackedContext",
    "PackedContextItem",
]
