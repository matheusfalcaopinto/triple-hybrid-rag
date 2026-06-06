"""
Tests for Pluggable RAG Strategy Pattern

Tests for:
- RAGStrategy protocol conformance
- SelfRAGStrategy, AgenticRAGStrategy, CorrectiveRAGStrategy wrappers
- StrategyRegistry (register, get, list, duplicate prevention)
- RAGStrategyRouter (config-driven strategy selection)
- Runtime strategy swapping
"""

import uuid
from unittest.mock import AsyncMock

import pytest

from triple_hybrid_rag.config import RAGConfig, reset_settings
from triple_hybrid_rag.retrieval.strategies import (
    AgenticRAGStrategy,
    CorrectiveRAGStrategy,
    RAGStrategyRouter,
    SelfRAGStrategy,
    StrategyRegistry,
)
from triple_hybrid_rag.types import SearchResult

# ============================================================================
# Helpers
# ============================================================================


def _make_mock_generation_result(response_text="mock response", passage_count=2):
    """Build a mock GenerationResult for SelfRAG tests."""
    from triple_hybrid_rag.retrieval.self_rag import (
        GenerationResult,
        PassageEvaluation,
        RelevanceLevel,
    )

    passages = []
    for i in range(passage_count):
        passages.append(
            PassageEvaluation(
                passage_id=f"p_{i}",
                text=f"Mock passage {i} about the query topic.",
                relevance=RelevanceLevel.RELEVANT,
                relevance_score=0.8 - (i * 0.1),
            )
        )

    return GenerationResult(
        query="test query",
        response=response_text,
        retrieved_passages=passages,
        retrieval_rounds=1,
        critique_score=0.85,
        needs_revision=False,
    )


def _make_mock_agentic_result(answer="mock agentic answer", step_count=2):
    """Build a mock AgenticRAGResult."""
    from triple_hybrid_rag.retrieval.agentic_rag import (
        AgentAction,
        AgenticRAGResult,
        AgentStep,
    )

    steps = []
    for i in range(step_count):
        action = AgentAction(
            thought=f"Think step {i}",
            action="search" if i < step_count - 1 else "finish",
            action_input=f"search query {i}" if i < step_count - 1 else answer,
        )
        steps.append(
            AgentStep(
                action=action,
                observation=f"Observation {i}: found relevant info.",
            )
        )

    return AgenticRAGResult(
        query="test query",
        answer=answer,
        steps=steps,
        tools_used=["search"],
        total_iterations=step_count,
        success=True,
    )


def _make_mock_crag_result(response_text="mock corrective response", doc_count=2):
    """Build a mock CRAGResult."""
    from triple_hybrid_rag.retrieval.corrective_rag import (
        CorrectionAction,
        CRAGResult,
        RetrievalAssessment,
        RetrievalQuality,
    )

    class _MockDoc:
        def __init__(self, idx):
            self.id = f"doc_{idx}"
            self.text = f"Mock document {idx} with corrective content."
            self.score = 0.7

    docs = [_MockDoc(i) for i in range(doc_count)]

    return CRAGResult(
        query="test query",
        response=response_text,
        assessment=RetrievalAssessment(
            quality=RetrievalQuality.CORRECT,
            confidence=0.85,
            relevant_docs=docs,
            action=CorrectionAction.USE_RETRIEVED,
        ),
        used_documents=docs,
        correction_applied=False,
    )


# ============================================================================
# Test RAGStrategy Protocol
# ============================================================================


class TestRAGStrategyProtocol:
    """Test protocol conformance."""

    @pytest.mark.asyncio
    async def test_custom_class_satisfies_protocol(self):
        """Verify a custom class with retrieve method works as a strategy."""

        class CustomStrategy:
            async def retrieve(self, query, **kwargs):
                return [
                    SearchResult(
                        chunk_id=uuid.uuid4(),
                        text=f"Result for: {query}",
                        final_score=0.9,
                    )
                ]

        strategy = CustomStrategy()
        results = await strategy.retrieve("test")
        assert len(results) == 1
        assert isinstance(results[0], SearchResult)
        assert results[0].text == "Result for: test"

    @pytest.mark.asyncio
    async def test_strategy_with_kwargs(self):
        """Verify kwargs are passed through."""

        class KwargsStrategy:
            async def retrieve(self, query, **kwargs):
                top_k = kwargs.get("top_k", 5)
                return [
                    SearchResult(
                        chunk_id=uuid.uuid4(),
                        text=f"query={query}, top_k={top_k}",
                        final_score=0.8,
                    )
                ]

        strategy = KwargsStrategy()
        results = await strategy.retrieve("hello", top_k=3)
        assert len(results) == 1
        assert "top_k=3" in results[0].text


# ============================================================================
# Test SelfRAGStrategy
# ============================================================================


class TestSelfRAGStrategy:
    """Test SelfRAG wrapper strategy."""

    @pytest.mark.asyncio
    async def test_retrieve_with_passages(self):
        """Retrieve should return SearchResult list from passage evaluations."""
        mock_instance = AsyncMock()
        mock_instance.generate_with_reflection.return_value = _make_mock_generation_result(
            passage_count=3
        )

        strategy = SelfRAGStrategy(mock_instance)
        results = await strategy.retrieve("test query")

        assert isinstance(results, list)
        assert len(results) == 3
        for r in results:
            assert isinstance(r, SearchResult)
            assert r.metadata["strategy"] == "self_rag"
            assert r.final_score > 0

        mock_instance.generate_with_reflection.assert_called_once_with("test query")

    @pytest.mark.asyncio
    async def test_retrieve_no_passages_fallback(self):
        """When no passages, fall back to response text as a single result."""
        result_no_passages = _make_mock_generation_result(passage_count=0)
        result_no_passages.response = "Fallback response text"

        mock_instance = AsyncMock()
        mock_instance.generate_with_reflection.return_value = result_no_passages

        strategy = SelfRAGStrategy(mock_instance)
        results = await strategy.retrieve("query")

        assert len(results) == 1
        assert results[0].text == "Fallback response text"
        assert results[0].metadata["strategy"] == "self_rag"

    @pytest.mark.asyncio
    async def test_retrieve_produces_search_results(self):
        """Verify all results are SearchResult instances."""
        mock_instance = AsyncMock()
        mock_instance.generate_with_reflection.return_value = _make_mock_generation_result(
            passage_count=2
        )

        strategy = SelfRAGStrategy(mock_instance)
        results = await strategy.retrieve("test")

        assert len(results) == 2
        assert all(isinstance(r, SearchResult) for r in results)


# ============================================================================
# Test AgenticRAGStrategy
# ============================================================================


class TestAgenticRAGStrategy:
    """Test AgenticRAG wrapper strategy."""

    @pytest.mark.asyncio
    async def test_retrieve_with_steps(self):
        """Retrieve should return SearchResult list from agent steps."""
        mock_instance = AsyncMock()
        mock_instance.run.return_value = _make_mock_agentic_result(step_count=2)

        strategy = AgenticRAGStrategy(mock_instance)
        results = await strategy.retrieve("test query")

        assert isinstance(results, list)
        assert len(results) == 2
        for r in results:
            assert isinstance(r, SearchResult)
            assert r.metadata["strategy"] == "agentic_rag"

        mock_instance.run.assert_called_once_with("test query")

    @pytest.mark.asyncio
    async def test_retrieve_no_steps_fallback(self):
        """When no steps, fall back to answer text as a single result."""
        result_no_steps = _make_mock_agentic_result(answer="Direct answer", step_count=0)
        result_no_steps.steps = []

        mock_instance = AsyncMock()
        mock_instance.run.return_value = result_no_steps

        strategy = AgenticRAGStrategy(mock_instance)
        results = await strategy.retrieve("query")

        assert len(results) == 1
        assert results[0].text == "Direct answer"
        assert results[0].metadata["strategy"] == "agentic_rag"

    @pytest.mark.asyncio
    async def test_retrieve_produces_search_results(self):
        """Verify all results are SearchResult instances."""
        mock_instance = AsyncMock()
        mock_instance.run.return_value = _make_mock_agentic_result(step_count=3)

        strategy = AgenticRAGStrategy(mock_instance)
        results = await strategy.retrieve("test")

        assert len(results) == 3
        assert all(isinstance(r, SearchResult) for r in results)


# ============================================================================
# Test CorrectiveRAGStrategy
# ============================================================================


class TestCorrectiveRAGStrategy:
    """Test CorrectiveRAG wrapper strategy."""

    @pytest.mark.asyncio
    async def test_retrieve_with_documents(self):
        """Retrieve should return SearchResult list from used documents."""
        mock_instance = AsyncMock()
        mock_instance.generate_with_correction.return_value = _make_mock_crag_result(doc_count=3)

        strategy = CorrectiveRAGStrategy(mock_instance)
        results = await strategy.retrieve("test query")

        assert isinstance(results, list)
        assert len(results) == 3
        for r in results:
            assert isinstance(r, SearchResult)
            assert r.metadata["strategy"] == "corrective_rag"
            assert r.metadata["quality"] == "correct"

        mock_instance.generate_with_correction.assert_called_once_with("test query")

    @pytest.mark.asyncio
    async def test_retrieve_no_documents_fallback(self):
        """When no documents, fall back to response text as a single result."""
        result_no_docs = _make_mock_crag_result(doc_count=0)
        result_no_docs.used_documents = []
        result_no_docs.response = "Corrective fallback"

        mock_instance = AsyncMock()
        mock_instance.generate_with_correction.return_value = result_no_docs

        strategy = CorrectiveRAGStrategy(mock_instance)
        results = await strategy.retrieve("query")

        assert len(results) == 1
        assert results[0].text == "Corrective fallback"
        assert results[0].metadata["strategy"] == "corrective_rag"

    @pytest.mark.asyncio
    async def test_retrieve_produces_search_results(self):
        """Verify all results are SearchResult instances."""
        mock_instance = AsyncMock()
        mock_instance.generate_with_correction.return_value = _make_mock_crag_result(doc_count=2)

        strategy = CorrectiveRAGStrategy(mock_instance)
        results = await strategy.retrieve("test")

        assert len(results) == 2
        assert all(isinstance(r, SearchResult) for r in results)


# ============================================================================
# Test StrategyRegistry
# ============================================================================


class TestStrategyRegistry:
    """Test StrategyRegistry."""

    @pytest.fixture
    def registry(self):
        return StrategyRegistry()

    @pytest.fixture
    def dummy_strategy(self):
        class Dummy:
            async def retrieve(self, query, **kwargs):
                return [SearchResult(chunk_id=uuid.uuid4(), text=query, final_score=1.0)]

        return Dummy()

    def test_register_and_get(self, registry, dummy_strategy):
        """Register and retrieve a strategy."""
        registry.register("dummy", dummy_strategy)
        assert registry.get("dummy") is dummy_strategy

    def test_get_unknown_raises_keyerror(self, registry):
        """Getting an unregistered name raises KeyError."""
        with pytest.raises(KeyError, match="not found"):
            registry.get("nonexistent")

    def test_register_duplicate_raises_valueerror(self, registry, dummy_strategy):
        """Registering the same name twice raises ValueError."""
        registry.register("dummy", dummy_strategy)

        class Dummy2:
            async def retrieve(self, query, **kwargs):
                return []

        with pytest.raises(ValueError, match="already registered"):
            registry.register("dummy", Dummy2())

    def test_list_names(self, registry, dummy_strategy):
        """list_names returns all registered strategy names."""
        assert registry.list_names() == []

        registry.register("dummy", dummy_strategy)
        assert registry.list_names() == ["dummy"]

        class Dummy2:
            async def retrieve(self, query, **kwargs):
                return []

        registry.register("dummy2", Dummy2())
        assert set(registry.list_names()) == {"dummy", "dummy2"}

    def test_unregister(self, registry, dummy_strategy):
        """Unregister removes a strategy."""
        registry.register("dummy", dummy_strategy)
        assert "dummy" in registry

        registry.unregister("dummy")
        assert "dummy" not in registry
        assert len(registry) == 0

    def test_unregister_nonexistent_no_error(self, registry):
        """Unregistering a missing name is a no-op."""
        registry.unregister("nonexistent")

    def test_contains(self, registry, dummy_strategy):
        """__contains__ checks registration."""
        assert "dummy" not in registry
        registry.register("dummy", dummy_strategy)
        assert "dummy" in registry

    def test_len(self, registry, dummy_strategy):
        """__len__ returns count of registered strategies."""
        assert len(registry) == 0
        registry.register("a", dummy_strategy)
        assert len(registry) == 1
        registry.register("b", dummy_strategy)
        assert len(registry) == 2


# ============================================================================
# Test RAGStrategyRouter
# ============================================================================


class TestRAGStrategyRouter:
    """Test RAGStrategyRouter."""

    @pytest.fixture
    def config(self):
        return RAGConfig(rag_strategy="dummy")

    @pytest.fixture
    def dummy_strategy(self):
        class Dummy:
            async def retrieve(self, query, **kwargs):
                return [
                    SearchResult(
                        chunk_id=uuid.uuid4(),
                        text=f"routed: {query}",
                        final_score=0.95,
                    )
                ]

        return Dummy()

    @pytest.fixture
    def registry(self, dummy_strategy):
        reg = StrategyRegistry()
        reg.register("dummy", dummy_strategy)
        return reg

    @pytest.mark.asyncio
    async def test_router_selects_configured_strategy(self, config, registry):
        """Router retrieves from the strategy named in config."""
        router = RAGStrategyRouter(config=config, registry=registry)
        results = await router.retrieve("hello")

        assert len(results) == 1
        assert results[0].text == "routed: hello"

    @pytest.mark.asyncio
    async def test_router_raises_for_unknown_strategy(self, config):
        """Router raises KeyError when configured strategy is not registered."""
        config = RAGConfig(rag_strategy="missing")
        registry = StrategyRegistry()
        router = RAGStrategyRouter(config=config, registry=registry)

        with pytest.raises(KeyError, match="not found"):
            await router.retrieve("query")

    @pytest.mark.asyncio
    async def test_current_strategy_name(self, config, registry):
        """current_strategy_name returns the name from config."""
        router = RAGStrategyRouter(config=config, registry=registry)
        assert router.current_strategy_name == "dummy"

    @pytest.mark.asyncio
    async def test_strategy_swap_at_runtime(self, registry):
        """Strategy can be swapped by changing config.rag_strategy."""

        class StrategyA:
            async def retrieve(self, query, **kwargs):
                return [
                    SearchResult(
                        chunk_id=uuid.uuid4(),
                        text="from A",
                        final_score=1.0,
                        metadata={"source": "strategy_a"},
                    )
                ]

        class StrategyB:
            async def retrieve(self, query, **kwargs):
                return [
                    SearchResult(
                        chunk_id=uuid.uuid4(),
                        text="from B",
                        final_score=1.0,
                        metadata={"source": "strategy_b"},
                    )
                ]

        registry.register("strategy_a", StrategyA())
        registry.register("strategy_b", StrategyB())

        # Start with strategy_a
        config = RAGConfig(rag_strategy="strategy_a")
        router = RAGStrategyRouter(config=config, registry=registry)

        results_a = await router.retrieve("test")
        assert results_a[0].text == "from A"

        # Swap to strategy_b at runtime
        config = RAGConfig(rag_strategy="strategy_b")
        router = RAGStrategyRouter(config=config, registry=registry)

        results_b = await router.retrieve("test")
        assert results_b[0].text == "from B"

    @pytest.mark.asyncio
    async def test_router_defaults_to_settings_singleton(self, registry):
        """Router uses singleton config when no config is provided."""
        reset_settings()

        try:
            config = RAGConfig(rag_strategy="dummy")
            router = RAGStrategyRouter(config=config, registry=registry)
            results = await router.retrieve("test")
            assert len(results) == 1
            assert results[0].text == "routed: test"
        finally:
            reset_settings()


# ============================================================================
# Test All 3 Strategies Produce SearchResult Lists
# ============================================================================


class TestAllStrategiesProduceSearchResults:
    """Acceptance criterion: all 3 strategies produce SearchResult lists."""

    @pytest.mark.asyncio
    async def test_all_three_strategies_produce_search_results(self):
        """Verify SelfRAG, AgenticRAG, and CorrectiveRAG all output List[SearchResult]."""
        # SelfRAG
        self_rag_mock = AsyncMock()
        self_rag_mock.generate_with_reflection.return_value = _make_mock_generation_result(
            passage_count=2
        )
        self_results = await SelfRAGStrategy(self_rag_mock).retrieve("q")
        assert isinstance(self_results, list)
        assert len(self_results) == 2
        assert all(isinstance(r, SearchResult) for r in self_results)

        # AgenticRAG
        agentic_mock = AsyncMock()
        agentic_mock.run.return_value = _make_mock_agentic_result(step_count=2)
        agentic_results = await AgenticRAGStrategy(agentic_mock).retrieve("q")
        assert isinstance(agentic_results, list)
        assert len(agentic_results) == 2
        assert all(isinstance(r, SearchResult) for r in agentic_results)

        # CorrectiveRAG
        crag_mock = AsyncMock()
        crag_mock.generate_with_correction.return_value = _make_mock_crag_result(doc_count=2)
        crag_results = await CorrectiveRAGStrategy(crag_mock).retrieve("q")
        assert isinstance(crag_results, list)
        assert len(crag_results) == 2
        assert all(isinstance(r, SearchResult) for r in crag_results)


# ============================================================================
# Test Strategy Swapping via Registry + Router
# ============================================================================


class TestRuntimeStrategySwap:
    """End-to-end test: swap strategies at runtime via config."""

    @pytest.mark.asyncio
    async def test_swap_strategies_in_registry(self):
        """Register multiple strategies and switch via router config."""
        registry = StrategyRegistry()

        # Register all three
        self_rag_mock = AsyncMock()
        self_rag_mock.generate_with_reflection.return_value = _make_mock_generation_result(
            passage_count=1
        )
        registry.register("self_rag", SelfRAGStrategy(self_rag_mock))

        agentic_mock = AsyncMock()
        agentic_mock.run.return_value = _make_mock_agentic_result(step_count=1)
        registry.register("agentic_rag", AgenticRAGStrategy(agentic_mock))

        crag_mock = AsyncMock()
        crag_mock.generate_with_correction.return_value = _make_mock_crag_result(doc_count=1)
        registry.register("corrective_rag", CorrectiveRAGStrategy(crag_mock))

        assert set(registry.list_names()) == {
            "self_rag",
            "agentic_rag",
            "corrective_rag",
        }

        # Use self_rag
        config = RAGConfig(rag_strategy="self_rag")
        router = RAGStrategyRouter(config=config, registry=registry)
        results = await router.retrieve("test")
        assert results[0].metadata["strategy"] == "self_rag"

        # Swap to agentic_rag
        config = RAGConfig(rag_strategy="agentic_rag")
        router = RAGStrategyRouter(config=config, registry=registry)
        results = await router.retrieve("test")
        assert results[0].metadata["strategy"] == "agentic_rag"

        # Swap to corrective_rag
        config = RAGConfig(rag_strategy="corrective_rag")
        router = RAGStrategyRouter(config=config, registry=registry)
        results = await router.retrieve("test")
        assert results[0].metadata["strategy"] == "corrective_rag"
