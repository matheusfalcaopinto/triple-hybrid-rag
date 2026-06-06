"""Tests for Answer-to-Corpus ingestion module."""

from __future__ import annotations

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.answer_to_corpus import (
    AnswerToCorpus,
    CorpusEntry,
)

# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def corpus() -> AnswerToCorpus:
    """Return a fresh AnswerToCorpus with default settings."""
    return AnswerToCorpus()


@pytest.fixture
def disabled_corpus() -> AnswerToCorpus:
    """Return an AnswerToCorpus configured with the feature disabled."""
    config = RAGConfig(rag_answer_corpus_enabled=False)
    return AnswerToCorpus(config=config)


@pytest.fixture
def high_threshold_corpus() -> AnswerToCorpus:
    """Return an AnswerToCorpus with a custom confidence threshold."""
    config = RAGConfig(
        rag_answer_corpus_enabled=True,
        rag_answer_corpus_confidence_threshold=0.9,
    )
    return AnswerToCorpus(config=config)


# ── Initialization ──────────────────────────────────────────────────────────


class TestInitialization:
    """AnswerToCorpus construction and configuration."""

    def test_default_threshold(self, corpus: AnswerToCorpus) -> None:
        assert corpus.confidence_threshold == 0.7

    def test_custom_threshold(self, high_threshold_corpus: AnswerToCorpus) -> None:
        assert high_threshold_corpus.confidence_threshold == 0.9

    def test_enabled_by_default(self, corpus: AnswerToCorpus) -> None:
        assert corpus.enabled is True

    def test_disabled_via_config(self, disabled_corpus: AnswerToCorpus) -> None:
        assert disabled_corpus.enabled is False

    def test_constructor_explicit_threshold_overrides_config(self) -> None:
        config = RAGConfig(rag_answer_corpus_confidence_threshold=0.5)
        c = AnswerToCorpus(config=config, confidence_threshold=0.8)
        assert c.confidence_threshold == 0.8

    def test_empty_corpus_size(self, corpus: AnswerToCorpus) -> None:
        assert corpus.size == 0


# ── is_searchable ───────────────────────────────────────────────────────────


class TestIsSearchable:
    """Confidence threshold checks."""

    def test_above_threshold_is_searchable(self, corpus: AnswerToCorpus) -> None:
        assert corpus.is_searchable(0.95) is True
        assert corpus.is_searchable(0.71) is True

    def test_at_threshold_is_searchable(self, corpus: AnswerToCorpus) -> None:
        assert corpus.is_searchable(0.7) is True

    def test_below_threshold_is_not_searchable(self, corpus: AnswerToCorpus) -> None:
        assert corpus.is_searchable(0.69) is False
        assert corpus.is_searchable(0.0) is False

    def test_high_threshold_config(self, high_threshold_corpus: AnswerToCorpus) -> None:
        assert high_threshold_corpus.is_searchable(0.9) is True
        assert high_threshold_corpus.is_searchable(0.89) is False


# ── ingest_answer ───────────────────────────────────────────────────────────


class TestIngestAnswer:
    """Storing answers in the corpus."""

    @pytest.mark.asyncio
    async def test_returns_entry_id(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer(
            "Paris is the capital of France.",
            confidence=0.95,
        )
        assert isinstance(entry_id, str)
        assert len(entry_id) > 0

    @pytest.mark.asyncio
    async def test_increments_size(self, corpus: AnswerToCorpus) -> None:
        assert corpus.size == 0
        await corpus.ingest_answer("First fact.", confidence=0.9)
        assert corpus.size == 1
        await corpus.ingest_answer("Second fact.", confidence=0.9)
        assert corpus.size == 2

    @pytest.mark.asyncio
    async def test_stores_sources(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer(
            "Fact with sources.",
            confidence=0.9,
            sources=["doc-1", "doc-2"],
        )
        entry = corpus._entries[entry_id]  # type: ignore[attr-defined]
        assert entry.sources == ("doc-1", "doc-2")

    @pytest.mark.asyncio
    async def test_stores_metadata(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer(
            "Fact with metadata.",
            confidence=0.9,
            metadata={"category": "geography", "source": "wikipedia"},
        )
        entry = corpus._entries[entry_id]  # type: ignore[attr-defined]
        assert entry.metadata == {"category": "geography", "source": "wikipedia"}

    @pytest.mark.asyncio
    async def test_strips_answer_text(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer(
            "  Spaced out fact.  ",
            confidence=0.9,
        )
        entry = corpus._entries[entry_id]  # type: ignore[attr-defined]
        assert entry.answer_text == "Spaced out fact."

    @pytest.mark.asyncio
    async def test_rejects_empty_text(self, corpus: AnswerToCorpus) -> None:
        with pytest.raises(ValueError, match="answer_text must be non-empty"):
            await corpus.ingest_answer("", confidence=0.9)
        with pytest.raises(ValueError, match="answer_text must be non-empty"):
            await corpus.ingest_answer("   ", confidence=0.9)

    @pytest.mark.asyncio
    async def test_rejects_low_confidence(self, corpus: AnswerToCorpus) -> None:
        with pytest.raises(ValueError, match="below threshold"):
            await corpus.ingest_answer("Low confidence fact.", confidence=0.3)

    @pytest.mark.asyncio
    async def test_rejects_when_disabled(self, disabled_corpus: AnswerToCorpus) -> None:
        with pytest.raises(ValueError, match="disabled"):
            await disabled_corpus.ingest_answer(
                "This will not be stored.",
                confidence=0.95,
            )


# ── search_corpus ───────────────────────────────────────────────────────────


class TestSearchCorpus:
    """Searching the corpus for relevant answers."""

    @pytest.mark.asyncio
    async def test_returns_matching_results(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Paris is the capital of France.", confidence=0.95)
        await corpus.ingest_answer("Berlin is the capital of Germany.", confidence=0.9)
        await corpus.ingest_answer("The sky is blue.", confidence=0.8)

        results = await corpus.search_corpus("capital of France", limit=10)

        assert len(results) >= 1
        texts = [r.answer_text for r in results]
        matching = [t for t in texts if "capital of France" in t or "Paris" in t]
        assert len(matching) >= 1, f"Expected a match, got texts: {texts}"

    @pytest.mark.asyncio
    async def test_results_ordered_by_relevance(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Python is a programming language.", confidence=0.95)
        await corpus.ingest_answer("Python is also a snake species.", confidence=0.9)

        results = await corpus.search_corpus("programming language", limit=5)

        assert len(results) >= 1
        best = results[0].answer_text
        assert "programming" in best

    @pytest.mark.asyncio
    async def test_respects_limit(self, corpus: AnswerToCorpus) -> None:
        for i in range(10):
            await corpus.ingest_answer(f"Fact number {i}.", confidence=0.9)

        results = await corpus.search_corpus("fact number", limit=3)
        assert len(results) <= 3

    @pytest.mark.asyncio
    async def test_empty_corpus_returns_empty(self, corpus: AnswerToCorpus) -> None:
        results = await corpus.search_corpus("anything")
        assert results == []

    @pytest.mark.asyncio
    async def test_empty_query_returns_empty(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Some fact.", confidence=0.9)
        results = await corpus.search_corpus("")
        assert results == []

    @pytest.mark.asyncio
    async def test_after_clear_returns_empty(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Temporary fact.", confidence=0.9)
        corpus.clear()
        results = await corpus.search_corpus("fact")
        assert results == []


# ─── Edge cases ─────────────────────────────────────────────────────────────


class TestEdgeCases:
    """Boundary and error conditions."""

    def test_clear_empty_corpus(self, corpus: AnswerToCorpus) -> None:
        corpus.clear()
        assert corpus.size == 0

    def test_size_after_clear(self, corpus: AnswerToCorpus) -> None:
        corpus._entries["test"] = CorpusEntry(
            entry_id="test",
            answer_text="test",
            confidence=1.0,
            sources=(),
            metadata={},
            timestamp=0.0,
        )
        corpus._tokenized["test"] = frozenset({"test"})
        assert corpus.size == 1
        corpus.clear()
        assert corpus.size == 0

    @pytest.mark.asyncio
    async def test_ingest_sets_timestamp(self, corpus: AnswerToCorpus) -> None:
        entry_id = await corpus.ingest_answer("Timely fact.", confidence=0.95)
        entry = corpus._entries[entry_id]  # type: ignore[attr-defined]
        assert entry.timestamp > 0

    @pytest.mark.asyncio
    async def test_search_results_are_corpus_entries(self, corpus: AnswerToCorpus) -> None:
        await corpus.ingest_answer("Searchable fact.", confidence=0.95)
        results = await corpus.search_corpus("fact", limit=5)
        assert len(results) >= 1
        assert isinstance(results[0], CorpusEntry)
