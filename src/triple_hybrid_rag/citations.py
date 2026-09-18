"""Deterministic citation formatting and answer verification.

The verifier is intentionally local-only. It checks answer labels against the
supplied citation objects, current evidence map, tenant boundary, and source
spans before accepting an answer as grounded.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from triple_hybrid_rag.contracts import Citation, EvidenceLink, PageRange, SpanOffsets

CITATION_LABEL_PATTERN = re.compile(r"\[c\d+\]")
FACTUAL_SIGNAL_REGEX: Final = (
    r"\b(is|are|was|were|has|have|had|must|shall|should|requires?|contains?|includes?|provides?|"
    r"supports?|costs?|within|before|after|during|per|percent)\b|\d|\$|%"
)
FACTUAL_SIGNAL_PATTERN = re.compile(
    FACTUAL_SIGNAL_REGEX,
    re.IGNORECASE,
)
ABSTENTION_PATTERN = re.compile(
    r"\b(i do not know|insufficient context|cannot answer|not enough context)\b", re.IGNORECASE
)
SUPPORT_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
SUPPORT_STOPWORDS: Final = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "or",
    "that",
    "the",
    "to",
    "with",
}


@dataclass(frozen=True)
class SourceSpan:
    """Current source text and offsets used to validate citation freshness."""

    tenant_id: str
    document_id: str
    chunk_id: str
    span_offsets: SpanOffsets
    text: str
    content_hash: str | None = None
    metadata: dict[str, Any] | None = None
    occurrence_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible source span payload."""

        return {
            "tenant_id": self.tenant_id,
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "occurrence_id": self.occurrence_id,
            "span_offsets": {
                "page_start": self.span_offsets.page_start,
                "page_end": self.span_offsets.page_end,
                "char_start": self.span_offsets.char_start,
                "char_end": self.span_offsets.char_end,
            },
            "text": self.text,
            "content_hash": self.content_hash,
            "metadata": dict(self.metadata or {}),
        }


@dataclass(frozen=True)
class CitationVerificationIssue:
    """Single deterministic citation verification issue."""

    code: str
    message: str
    label: str | None = None
    evidence_id: str | None = None


@dataclass(frozen=True)
class CitationVerificationResult:
    """Result of verifying one answer against a supplied evidence map."""

    status: str
    issues: list[CitationVerificationIssue]
    cited_labels: list[str]

    @property
    def accepted(self) -> bool:
        """Whether the answer may be returned as grounded."""

        return self.status == "verified"

    @property
    def abstained(self) -> bool:
        """Whether the verifier requires abstention rather than an answer."""

        return self.status == "abstain"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible verification payload."""

        return {
            "status": self.status,
            "accepted": self.accepted,
            "abstained": self.abstained,
            "cited_labels": list(self.cited_labels),
            "issues": [
                {
                    "code": issue.code,
                    "message": issue.message,
                    "label": issue.label,
                    "evidence_id": issue.evidence_id,
                }
                for issue in self.issues
            ],
        }


def format_citation_label(index: int) -> str:
    """Format the target-native citation label for a one-based index."""

    if index < 1:
        raise ValueError("citation index must be one-based")
    return f"[c{index}]"


def format_citations(
    evidence_links: Sequence[EvidenceLink],
    *,
    tenant_id: str,
) -> list[Citation]:
    """Create target-native citations from ordered evidence links.

    Args:
        evidence_links: Candidate evidence links selected for the answer.
        tenant_id: Tenant the answer is being generated for.

    Returns:
        Citations labeled ``[c1]``, ``[c2]``, ... with each label backed by
        exactly one current evidence link.
    """

    citations: list[Citation] = []
    for index, evidence in enumerate(evidence_links, start=1):
        label = format_citation_label(index)
        labeled_evidence = replace(evidence, citation_label=label)
        citations.append(
            Citation(
                citation_id=f"citation-{index}",
                tenant_id=tenant_id,
                label=label,
                evidence_links=[labeled_evidence],
                document_id=evidence.document_id,
                chunk_id=evidence.chunk_id,
                occurrence_id=evidence.occurrence_id,
                page_range=_page_range_from_span(evidence.span_offsets),
                quoted_text=_quoted_text_from_evidence(evidence),
                title=_optional_string(evidence.metadata.get("title")),
                source_uri=_optional_string(evidence.metadata.get("source_uri")),
                metadata={
                    "evidence_ids": [evidence.evidence_id],
                    "source_span_ids": [evidence.evidence_id],
                    "claim_ids": _claim_ids_from_metadata(evidence.metadata),
                },
            )
        )
    return citations


def _claim_ids_from_metadata(metadata: Mapping[str, Any]) -> list[str]:
    value = metadata.get("claim_ids")
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        return [str(item) for item in value if item]
    return []


def verify_answer_citations(
    answer: str,
    citations: Sequence[Citation],
    *,
    evidence_map: Mapping[str, EvidenceLink],
    source_spans: Mapping[str, SourceSpan | Mapping[str, Any]],
    tenant_id: str,
) -> CitationVerificationResult:
    """Verify an answer against current evidence and source spans.

    Args:
        answer: Generated answer text.
        citations: Citation objects the generator was allowed to use.
        evidence_map: Current evidence links keyed by evidence id.
        source_spans: Current source spans keyed by evidence id.
        tenant_id: Tenant boundary for verification.

    Returns:
        Verification status plus deterministic rejection/abstention issues.
    """

    labels_in_answer = _labels_in_answer(answer)
    issues: list[CitationVerificationIssue] = []
    citations_by_label = {citation.label: citation for citation in citations}

    if _should_abstain_without_citations(answer, labels_in_answer):
        return CitationVerificationResult(
            status="abstain",
            cited_labels=labels_in_answer,
            issues=[
                CitationVerificationIssue(
                    code="missing_factual_citation",
                    message="Factual answer contains no citation labels.",
                )
            ],
        )

    for label in labels_in_answer:
        citation = citations_by_label.get(label)
        if citation is None:
            issues.append(
                CitationVerificationIssue(
                    code="unknown_citation",
                    message="Answer cites a label not supplied to the verifier.",
                    label=label,
                )
            )
            continue
        issues.extend(_verify_citation(citation, evidence_map, source_spans, tenant_id))

    issues.extend(_verify_answer_claim_support(answer, citations_by_label))

    if issues:
        return CitationVerificationResult(
            status="rejected", issues=issues, cited_labels=labels_in_answer
        )
    return CitationVerificationResult(status="verified", issues=[], cited_labels=labels_in_answer)


def verify_planner_answer_or_abstain(
    answer: str,
    citations: Sequence[Citation],
    *,
    evidence_map: Mapping[str, EvidenceLink],
    source_spans: Mapping[str, SourceSpan | Mapping[str, Any]],
    tenant_id: str,
    min_evidence_count: int = 1,
) -> CitationVerificationResult:
    """Verify a planned answer or require abstention when evidence is insufficient.

    Args:
        answer: Candidate answer text from a planned retrieval route.
        citations: Citation objects available to the answer generator.
        evidence_map: Current evidence links keyed by evidence id.
        source_spans: Current source spans keyed by evidence id.
        tenant_id: Tenant boundary for verification.
        min_evidence_count: Minimum current evidence links required before an
            answer can be considered.

    Returns:
        Citation verification result. Insufficient evidence returns ``abstain``;
        otherwise normal citation verification is still applied.
    """

    current_evidence_ids = {
        evidence.evidence_id
        for citation in citations
        for evidence in citation.evidence_links
        if evidence.evidence_id in evidence_map and evidence.evidence_id in source_spans
    }
    if len(current_evidence_ids) < min_evidence_count:
        return CitationVerificationResult(
            status="abstain",
            cited_labels=_labels_in_answer(answer),
            issues=[
                CitationVerificationIssue(
                    code="insufficient_context",
                    message="Planner did not retrieve enough current cited evidence to answer.",
                )
            ],
        )
    return verify_answer_citations(
        answer,
        citations,
        evidence_map=evidence_map,
        source_spans=source_spans,
        tenant_id=tenant_id,
    )


def evidence_map_from_citations(citations: Sequence[Citation]) -> dict[str, EvidenceLink]:
    """Build an evidence map from citation evidence links."""

    return {
        evidence.evidence_id: evidence
        for citation in citations
        for evidence in citation.evidence_links
    }


def source_spans_from_citations(citations: Sequence[Citation]) -> dict[str, SourceSpan]:
    """Build a source-span map from citation quoted text and evidence offsets."""

    spans: dict[str, SourceSpan] = {}
    for citation in citations:
        for evidence in citation.evidence_links:
            spans[evidence.evidence_id] = SourceSpan(
                tenant_id=evidence.tenant_id,
                document_id=evidence.document_id,
                chunk_id=evidence.chunk_id,
                span_offsets=evidence.span_offsets,
                text=_quoted_text_from_citation(citation, evidence),
                content_hash=_optional_string(evidence.metadata.get("content_hash")),
                metadata=dict(evidence.metadata),
                occurrence_id=evidence.occurrence_id,
            )
    return spans


def _verify_citation(
    citation: Citation,
    evidence_map: Mapping[str, EvidenceLink],
    source_spans: Mapping[str, SourceSpan | Mapping[str, Any]],
    tenant_id: str,
) -> list[CitationVerificationIssue]:
    issues: list[CitationVerificationIssue] = []
    if citation.tenant_id != tenant_id:
        issues.append(
            CitationVerificationIssue(
                code="cross_tenant_citation",
                message="Citation tenant differs from verifier tenant.",
                label=citation.label,
            )
        )
    if not citation.evidence_links:
        return [
            *issues,
            CitationVerificationIssue(
                code="insufficient_context",
                message="Citation has no evidence links.",
                label=citation.label,
            ),
        ]

    for linked_evidence in citation.evidence_links:
        if citation.occurrence_id != linked_evidence.occurrence_id:
            issues.append(
                CitationVerificationIssue(
                    code="stale_span",
                    message="Citation occurrence differs from its linked evidence.",
                    label=citation.label,
                    evidence_id=linked_evidence.evidence_id,
                )
            )
        current = evidence_map.get(linked_evidence.evidence_id)
        if current is None:
            issues.append(
                CitationVerificationIssue(
                    code="evidence_not_in_map",
                    message="Citation references evidence omitted from the supplied evidence map.",
                    label=citation.label,
                    evidence_id=linked_evidence.evidence_id,
                )
            )
            continue
        issues.extend(_verify_evidence(linked_evidence, current, source_spans, citation, tenant_id))
    return issues


def _verify_evidence(
    linked_evidence: EvidenceLink,
    current: EvidenceLink,
    source_spans: Mapping[str, SourceSpan | Mapping[str, Any]],
    citation: Citation,
    tenant_id: str,
) -> list[CitationVerificationIssue]:
    issues: list[CitationVerificationIssue] = []
    if linked_evidence.tenant_id != tenant_id or current.tenant_id != tenant_id:
        issues.append(
            CitationVerificationIssue(
                code="cross_tenant_citation",
                message="Evidence tenant differs from verifier tenant.",
                label=citation.label,
                evidence_id=linked_evidence.evidence_id,
            )
        )
    if _evidence_signature(linked_evidence) != _evidence_signature(current):
        issues.append(
            CitationVerificationIssue(
                code="stale_span",
                message="Citation evidence no longer matches the current source span.",
                label=citation.label,
                evidence_id=linked_evidence.evidence_id,
            )
        )
    span = _coerce_source_span(source_spans.get(linked_evidence.evidence_id))
    if span is None:
        issues.append(
            CitationVerificationIssue(
                code="insufficient_context",
                message="Citation source span is missing from the supplied source span map.",
                label=citation.label,
                evidence_id=linked_evidence.evidence_id,
            )
        )
        return issues
    if _source_span_signature(span) != _evidence_signature(current):
        issues.append(
            CitationVerificationIssue(
                code="stale_span",
                message="Current source span does not match current evidence metadata.",
                label=citation.label,
                evidence_id=linked_evidence.evidence_id,
            )
        )
    if not span.text.strip() or not _quoted_text_supported(citation.quoted_text, span.text):
        issues.append(
            CitationVerificationIssue(
                code="insufficient_context",
                message="Citation quote is not supported by the supplied source span text.",
                label=citation.label,
                evidence_id=linked_evidence.evidence_id,
            )
        )
    return issues


def _labels_in_answer(answer: str) -> list[str]:
    return list(dict.fromkeys(CITATION_LABEL_PATTERN.findall(answer)))


def _verify_answer_claim_support(
    answer: str, citations_by_label: Mapping[str, Citation]
) -> list[CitationVerificationIssue]:
    issues: list[CitationVerificationIssue] = []
    clauses = [clause.strip() for clause in re.split(r"[.;!?]|\band\b|\bbut\b", answer)]
    for clause in clauses:
        claim_tokens = _support_tokens(CITATION_LABEL_PATTERN.sub("", clause))
        if not clause or (not FACTUAL_SIGNAL_PATTERN.search(clause) and len(claim_tokens) < 2):
            continue
        labels = _labels_in_answer(clause)
        if not labels:
            issues.append(
                CitationVerificationIssue(
                    code="unsupported_claim",
                    message="Factual answer clause is not tied to a citation label.",
                )
            )
            continue
        if not claim_tokens:
            continue
        support_tokens: set[str] = set()
        for label in labels:
            citation = citations_by_label.get(label)
            if citation is None:
                continue
            support_tokens.update(_support_tokens(citation.quoted_text))
        missing_tokens = claim_tokens - support_tokens
        if missing_tokens:
            issues.append(
                CitationVerificationIssue(
                    code="unsupported_claim",
                    message="Citation text does not support all factual claim terms.",
                    label=labels[0],
                )
            )
    return issues


def _support_tokens(text: str) -> set[str]:
    return {
        token
        for token in SUPPORT_TOKEN_PATTERN.findall(text.lower())
        if token not in SUPPORT_STOPWORDS and len(token) > 1
    }


def _should_abstain_without_citations(answer: str, labels: Sequence[str]) -> bool:
    stripped = answer.strip()
    if not stripped or labels or ABSTENTION_PATTERN.search(stripped):
        return False
    sentences = [
        sentence.strip() for sentence in re.split(r"[.!?]\s+", stripped) if sentence.strip()
    ]
    return any(
        len(sentence.split()) >= 4 and FACTUAL_SIGNAL_PATTERN.search(sentence)
        for sentence in sentences
    )


def _page_range_from_span(span: SpanOffsets) -> PageRange:
    page_start = span.page_start or 1
    page_end = span.page_end or page_start
    return PageRange(page_start=page_start, page_end=page_end)


def _quoted_text_from_evidence(evidence: EvidenceLink) -> str:
    for key in ("span_text", "quoted_text", "source_text", "text"):
        value = evidence.metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _quoted_text_from_citation(citation: Citation, evidence: EvidenceLink) -> str:
    if citation.quoted_text.strip():
        return citation.quoted_text.strip()
    return _quoted_text_from_evidence(evidence)


def _optional_string(value: object) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def _evidence_signature(evidence: EvidenceLink) -> tuple[str, str, str, str | None, SpanOffsets]:
    return (
        evidence.tenant_id,
        evidence.document_id,
        evidence.chunk_id,
        evidence.occurrence_id,
        evidence.span_offsets,
    )


def _source_span_signature(span: SourceSpan) -> tuple[str, str, str, str | None, SpanOffsets]:
    return (span.tenant_id, span.document_id, span.chunk_id, span.occurrence_id, span.span_offsets)


def _coerce_source_span(value: SourceSpan | Mapping[str, Any] | None) -> SourceSpan | None:
    if value is None:
        return None
    if isinstance(value, SourceSpan):
        return value
    span_offsets = value.get("span_offsets")
    if isinstance(span_offsets, SpanOffsets):
        offsets = span_offsets
    elif isinstance(span_offsets, Mapping):
        offsets = SpanOffsets.from_dict(span_offsets)
    else:
        return None
    return SourceSpan(
        tenant_id=str(value.get("tenant_id", "")),
        document_id=str(value.get("document_id", "")),
        chunk_id=str(value.get("chunk_id", "")),
        occurrence_id=_optional_string(value.get("occurrence_id")),
        span_offsets=offsets,
        text=str(value.get("text", "")),
        content_hash=_optional_string(value.get("content_hash")),
        metadata=dict(value.get("metadata", {})),
    )


def _quoted_text_supported(quoted_text: str, source_text: str) -> bool:
    quote = " ".join(quoted_text.lower().split())
    source = " ".join(source_text.lower().split())
    return bool(quote) and quote in source


__all__ = [
    "CitationVerificationIssue",
    "CitationVerificationResult",
    "SourceSpan",
    "evidence_map_from_citations",
    "format_citation_label",
    "format_citations",
    "source_spans_from_citations",
    "verify_answer_citations",
]
