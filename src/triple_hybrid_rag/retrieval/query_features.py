"""Deterministic query feature extraction for adaptive routing.

Features:
- Token count using local regex tokenization
- Entity density from quoted, acronym, and capitalized phrase heuristics
- Natural-language and conceptual query indicators for routing decisions
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_'-]*")
_QUOTED_PATTERN = re.compile(r"[\"']([^\"']+)[\"']")
_ACRONYM_PATTERN = re.compile(r"\b[A-Z][A-Z0-9]{1,}\b")
_CAPITALIZED_ENTITY_PATTERN = re.compile(r"\b[A-Z][a-zA-Z0-9]+\b")

_QUESTION_STARTERS = {
    "what",
    "which",
    "who",
    "when",
    "where",
    "why",
    "how",
    "can",
    "could",
    "should",
    "would",
    "is",
    "are",
    "do",
    "does",
}
_CONCEPTUAL_TERMS = {
    "why",
    "explain",
    "understand",
    "concept",
    "conceptual",
    "theory",
    "principle",
    "relationship",
    "tradeoff",
    "tradeoffs",
    "architecture",
    "patterns",
    "meaning",
    "reason",
    "cause",
}
_EXACT_LOOKUP_TERMS = {"id", "uuid", "sku", "code", "error", "token", "hash", "key"}


@dataclass(frozen=True)
class QueryFeatures:
    """Local deterministic features used by the adaptive query router."""

    query: str
    tokens: tuple[str, ...]
    token_count: int
    entities: tuple[str, ...]
    entity_count: int
    entity_density: float
    is_short_exact: bool
    is_natural_language: bool
    conceptual_score: float
    reasons: tuple[str, ...] = field(default_factory=tuple)


def extract_query_features(query: str) -> QueryFeatures:
    """Extract dependency-free routing features from a query.

    Args:
        query: User query text.

    Returns:
        QueryFeatures with token, entity-density, and language heuristics.
    """

    normalized_query = query.strip()
    tokens = tuple(match.group(0) for match in _TOKEN_PATTERN.finditer(normalized_query))
    token_count = len(tokens)
    lower_tokens = {token.lower() for token in tokens}
    entities = _extract_entities(normalized_query)
    entity_count = len(entities)
    entity_density = entity_count / token_count if token_count > 0 else 0.0

    quoted_exact = bool(_QUOTED_PATTERN.fullmatch(normalized_query))
    lookup_marker = any(token.lower() in _EXACT_LOOKUP_TERMS for token in tokens)
    is_short_exact = quoted_exact or token_count <= 2 or (token_count <= 5 and lookup_marker)

    starts_like_question = bool(tokens and tokens[0].lower() in _QUESTION_STARTERS)
    has_sentence_shape = token_count >= 6 and bool(
        re.search(r"\b(the|a|an|to|of|for|with|in)\b", normalized_query, re.IGNORECASE)
    )
    is_natural_language = (
        normalized_query.endswith("?") or starts_like_question or has_sentence_shape
    )

    conceptual_hits = len(lower_tokens.intersection(_CONCEPTUAL_TERMS))
    conceptual_score = min(
        (conceptual_hits / 3.0) + (0.25 if is_natural_language and token_count >= 6 else 0.0),
        1.0,
    )

    reasons: list[str] = []
    if entity_density >= 0.35 and entity_count >= 2:
        reasons.append("entity_dense")
    if is_short_exact:
        reasons.append("short_exact")
    if is_natural_language:
        reasons.append("natural_language")
    if conceptual_score >= 0.5:
        reasons.append("conceptual")

    return QueryFeatures(
        query=query,
        tokens=tokens,
        token_count=token_count,
        entities=entities,
        entity_count=entity_count,
        entity_density=entity_density,
        is_short_exact=is_short_exact,
        is_natural_language=is_natural_language,
        conceptual_score=conceptual_score,
        reasons=tuple(reasons),
    )


def _extract_entities(query: str) -> tuple[str, ...]:
    entities: list[str] = []
    entities.extend(match.group(1).strip() for match in _QUOTED_PATTERN.finditer(query))
    entities.extend(match.group(0).strip() for match in _ACRONYM_PATTERN.finditer(query))
    entities.extend(match.group(0).strip() for match in _CAPITALIZED_ENTITY_PATTERN.finditer(query))

    seen: set[str] = set()
    unique_entities: list[str] = []
    for entity in entities:
        normalized = entity.strip()
        if not normalized or normalized.lower() in _QUESTION_STARTERS:
            continue
        dedupe_key = normalized.casefold()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        unique_entities.append(normalized)
    return tuple(unique_entities)
