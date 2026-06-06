"""Load and validate the deterministic retrieval corpus fixture."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

CORPUS_DIR = Path(__file__).resolve().parent
DOCUMENTS_PATH = CORPUS_DIR / "documents.json"
QUERIES_PATH = CORPUS_DIR / "queries.json"
EXPECTED_TOPICS = ("science", "history", "technology", "law", "medicine")


def load_documents() -> list[dict[str, Any]]:
    """Return corpus documents from the fixture JSON file."""

    return _load_json_list(DOCUMENTS_PATH)


def load_queries() -> list[dict[str, Any]]:
    """Return corpus queries from the fixture JSON file."""

    return _load_json_list(QUERIES_PATH)


def validate_corpus(
    documents: list[dict[str, Any]] | None = None,
    queries: list[dict[str, Any]] | None = None,
) -> None:
    """Validate fixture shape and auditable relevance anchors.

    Args:
        documents: Optional preloaded documents.
        queries: Optional preloaded queries.

    Raises:
        AssertionError: If the deterministic corpus contract is violated.
    """

    docs = documents if documents is not None else load_documents()
    qs = queries if queries is not None else load_queries()

    assert len(docs) == 50
    assert len(qs) == 25

    doc_ids = {doc["id"] for doc in docs}
    assert len(doc_ids) == 50

    for topic in EXPECTED_TOPICS:
        topic_docs = [doc for doc in docs if doc["topic"] == topic]
        topic_queries = [query for query in qs if query["topic"] == topic]
        assert len(topic_docs) == 10
        assert len(topic_queries) == 5

    documents_by_id = {doc["id"]: doc for doc in docs}
    for query in qs:
        relevant_ids = set(query["relevance_judgments"])
        assert len(relevant_ids) == 2
        assert relevant_ids <= doc_ids
        assert set(query["expected_terms"]).issubset(set(tokenize(query["text"])))
        for doc_id in relevant_ids:
            document = documents_by_id[doc_id]
            assert document["topic"] == query["topic"]
            doc_tokens = set(tokenize(document["text"]))
            assert set(query["expected_terms"]).issubset(doc_tokens)
            assert document["metadata"]["query_anchor"] == query["anchor"]


def tokenize(text: str) -> list[str]:
    """Tokenize fixture text with a transparent lowercase word matcher."""

    return re.findall(r"[a-z0-9]+", text.lower())


def lexical_search(query_text: str, documents: list[dict[str, Any]], top_k: int = 10) -> list[str]:
    """Rank documents by deterministic local token overlap.

    Args:
        query_text: Query text to search.
        documents: Corpus documents.
        top_k: Maximum number of document IDs to return.

    Returns:
        Ranked document IDs sorted by score, topic-independent tie breakers, then ID.
    """

    query_tokens = set(tokenize(query_text))
    ranked: list[tuple[float, int, str]] = []
    for doc in documents:
        doc_tokens = tokenize(doc["text"])
        term_overlap = sum(1 for token in query_tokens if token in doc_tokens)
        exact_phrase_bonus = 1.0 if doc["metadata"]["anchor_phrase"] in doc["text"].lower() else 0.0
        score = float(term_overlap) + exact_phrase_bonus
        ranked.append((score, -int(doc["metadata"]["ordinal"]), doc["id"]))

    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [doc_id for score, _ordinal, doc_id in ranked[:top_k] if score > 0.0]


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, list)
    return payload


if __name__ == "__main__":
    validate_corpus()
    print("retrieval corpus fixture is valid: 50 documents, 25 queries")
