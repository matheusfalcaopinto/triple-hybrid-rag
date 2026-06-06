"""
Pluggable RAG Strategy Pattern

Provides a Protocol-based strategy system that allows SelfRAG, AgenticRAG,
and CorrectiveRAG to be swapped at runtime via configuration.

Components:
- RAGStrategy: Protocol defining the retrieve interface
- SelfRAGStrategy: Strategy wrapping Self-RAG
- AgenticRAGStrategy: Strategy wrapping Agentic RAG
- CorrectiveRAGStrategy: Strategy wrapping Corrective RAG
- StrategyRegistry: Dict-backed registry for named strategies
- RAGStrategyRouter: Config-driven strategy selector
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Protocol, runtime_checkable

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.types import SearchResult

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# PROTOCOL
# ═══════════════════════════════════════════════════════════════════════════════


@runtime_checkable
class RAGStrategy(Protocol):
    """
    Protocol for pluggable RAG strategies.

    Any class implementing ``async def retrieve(query: str, **kwargs) -> List[SearchResult]``
    satisfies this protocol. No explicit inheritance required.
    """

    async def retrieve(self, query: str, **kwargs: Any) -> list[SearchResult]:
        """
        Retrieve search results for the given query.

        Args:
            query: User query string.
            **kwargs: Strategy-specific parameters.

        Returns:
            List of SearchResult objects.
        """
        ...


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════════════════


class SelfRAGStrategy:
    """
    Strategy wrapping Self-RAG (self-reflective retrieval).

    Delegates to an existing :class:`~triple_hybrid_rag.retrieval.self_rag.SelfRAG`
    instance and converts its :class:`GenerationResult` into a list of
    :class:`SearchResult` objects.
    """

    def __init__(self, self_rag_instance: Any) -> None:
        """
        Args:
            self_rag_instance: A configured ``SelfRAG`` instance.
        """
        self._self_rag = self_rag_instance

    async def retrieve(self, query: str, **kwargs: Any) -> list[SearchResult]:
        """
        Retrieve results via Self-RAG reflection pipeline.

        Args:
            query: User query string.
            **kwargs: Forwarded to the underlying SelfRAG instance.

        Returns:
            List of SearchResult objects built from passage evaluations.
        """
        result = await self._self_rag.generate_with_reflection(query)

        if not result.retrieved_passages:
            # No passages retrieved — return a single result with the response
            sr = SearchResult(
                chunk_id=uuid.uuid4(),
                parent_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                text=result.response,
                final_score=result.critique_score,
                metadata={
                    "strategy": "self_rag",
                    "retrieval_rounds": result.retrieval_rounds,
                    "needs_revision": result.needs_revision,
                    **result.metadata,
                },
            )
            return [sr]

        results: list[SearchResult] = []
        for passage in result.retrieved_passages:
            score = passage.relevance_score
            sr = SearchResult(
                chunk_id=uuid.uuid4(),
                parent_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                text=passage.text,
                final_score=score,
                metadata={
                    "strategy": "self_rag",
                    "passage_id": passage.passage_id,
                    "relevance": passage.relevance.value if passage.relevance else "unknown",
                    "support": passage.support.value if passage.support else "unknown",
                    "retrieval_rounds": result.retrieval_rounds,
                },
            )
            results.append(sr)

        return results


class AgenticRAGStrategy:
    """
    Strategy wrapping Agentic RAG (tool-using agents).

    Delegates to an existing :class:`~triple_hybrid_rag.retrieval.agentic_rag.AgenticRAG`
    instance and converts its :class:`AgenticRAGResult` into a list of
    :class:`SearchResult` objects.
    """

    def __init__(self, agentic_rag_instance: Any) -> None:
        """
        Args:
            agentic_rag_instance: A configured ``AgenticRAG`` instance.
        """
        self._agentic_rag = agentic_rag_instance

    async def retrieve(self, query: str, **kwargs: Any) -> list[SearchResult]:
        """
        Retrieve results via agentic tool-using pipeline.

        Args:
            query: User query string.
            **kwargs: Forwarded to the underlying AgenticRAG instance.

        Returns:
            List of SearchResult objects built from agent steps.
        """
        result = await self._agentic_rag.run(query)

        if not result.steps:
            # No steps — return the final answer as a single result
            sr = SearchResult(
                chunk_id=uuid.uuid4(),
                parent_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                text=result.answer,
                final_score=1.0 if result.success else 0.0,
                metadata={
                    "strategy": "agentic_rag",
                    "total_iterations": result.total_iterations,
                    "tools_used": ",".join(result.tools_used),
                    "success": result.success,
                    **result.metadata,
                },
            )
            return [sr]

        results: list[SearchResult] = []
        for step in result.steps:
            sr = SearchResult(
                chunk_id=uuid.uuid4(),
                parent_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                text=step.observation if step.observation else step.action.action_input,
                final_score=0.8,
                metadata={
                    "strategy": "agentic_rag",
                    "action": step.action.action,
                    "thought": step.action.thought,
                    "total_iterations": result.total_iterations,
                    "tools_used": ",".join(result.tools_used),
                },
            )
            results.append(sr)

        return results


class CorrectiveRAGStrategy:
    """
    Strategy wrapping Corrective RAG (corrective retrieval).

    Delegates to an existing :class:`~triple_hybrid_rag.retrieval.corrective_rag.CorrectiveRAG`
    instance and converts its :class:`CRAGResult` into a list of
    :class:`SearchResult` objects.
    """

    def __init__(self, corrective_rag_instance: Any) -> None:
        """
        Args:
            corrective_rag_instance: A configured ``CorrectiveRAG`` instance.
        """
        self._corrective_rag = corrective_rag_instance

    async def retrieve(self, query: str, **kwargs: Any) -> list[SearchResult]:
        """
        Retrieve results via corrective retrieval pipeline.

        Args:
            query: User query string.
            **kwargs: Forwarded to the underlying CorrectiveRAG instance.

        Returns:
            List of SearchResult objects built from used documents.
        """
        result = await self._corrective_rag.generate_with_correction(query)

        if not result.used_documents:
            # No documents used — return the response as a single result
            sr = SearchResult(
                chunk_id=uuid.uuid4(),
                parent_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                text=result.response,
                final_score=result.assessment.confidence,
                metadata={
                    "strategy": "corrective_rag",
                    "quality": result.assessment.quality.value,
                    "correction_applied": result.correction_applied,
                    "refined_query": result.refined_query,
                    **result.metadata,
                },
            )
            return [sr]

        results: list[SearchResult] = []
        for i, doc in enumerate(result.used_documents):
            text = _extract_doc_text(doc)
            sr = SearchResult(
                chunk_id=uuid.uuid4(),
                parent_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                text=text,
                final_score=result.assessment.confidence,
                metadata={
                    "strategy": "corrective_rag",
                    "doc_index": i,
                    "quality": result.assessment.quality.value,
                    "correction_applied": result.correction_applied,
                    "refined_query": result.refined_query,
                },
            )
            results.append(sr)

        return results


def _extract_doc_text(doc: Any) -> str:
    """Extract text content from a document object of unknown type."""
    if hasattr(doc, "text"):
        return str(doc.text)
    if hasattr(doc, "content"):
        return str(doc.content)
    if isinstance(doc, dict):
        return str(doc.get("text", doc.get("content", "")))
    return str(doc)


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════


class StrategyRegistry:
    """
    Registry mapping strategy names to :class:`RAGStrategy` instances.

    Supports dynamic registration and retrieval of strategies at runtime.

    Usage::

        registry = StrategyRegistry()
        registry.register("self_rag", SelfRAGStrategy(self_rag))
        strategy = registry.get("self_rag")
        names = registry.list_names()
    """

    def __init__(self) -> None:
        self._strategies: dict[str, RAGStrategy] = {}

    def register(self, name: str, strategy: RAGStrategy) -> None:
        """
        Register a named strategy.

        Args:
            name: Unique strategy name (e.g. ``"self_rag"``).
            strategy: Strategy instance implementing the retrieve protocol.

        Raises:
            ValueError: If the name is already registered.
        """
        if name in self._strategies:
            raise ValueError(f"Strategy '{name}' is already registered")
        self._strategies[name] = strategy

    def unregister(self, name: str) -> None:
        """
        Remove a strategy from the registry.

        Args:
            name: Strategy name to remove.
        """
        self._strategies.pop(name, None)

    def get(self, name: str) -> RAGStrategy:
        """
        Retrieve a strategy by name.

        Args:
            name: Strategy name.

        Returns:
            The registered strategy instance.

        Raises:
            KeyError: If the name is not registered.
        """
        if name not in self._strategies:
            raise KeyError(f"Strategy '{name}' not found. Available: {self.list_names()}")
        return self._strategies[name]

    def list_names(self) -> list[str]:
        """Return all registered strategy names."""
        return list(self._strategies.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._strategies

    def __len__(self) -> int:
        return len(self._strategies)


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY ROUTER
# ═══════════════════════════════════════════════════════════════════════════════


class RAGStrategyRouter:
    """
    Config-driven router that selects a strategy from the registry.

    Reads ``config.rag_strategy`` to determine which strategy to use for
    each retrieval request.

    Usage::

        router = RAGStrategyRouter(config=settings)
        router.registry.register("self_rag", SelfRAGStrategy(self_rag))
        results = await router.retrieve("What is Python?")
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        registry: StrategyRegistry | None = None,
    ) -> None:
        """
        Args:
            config: RAGConfig instance (defaults to singleton settings).
            registry: StrategyRegistry (creates a new one if not provided).
        """
        self._config = config or get_settings()
        self.registry = registry or StrategyRegistry()

    async def retrieve(self, query: str, **kwargs: Any) -> list[SearchResult]:
        """
        Route retrieval to the configured strategy.

        Args:
            query: User query string.
            **kwargs: Forwarded to the selected strategy's retrieve method.

        Returns:
            List of SearchResult objects from the selected strategy.

        Raises:
            KeyError: If the configured strategy name is not in the registry.
        """
        strategy_name = self._config.rag_strategy
        strategy = self.registry.get(strategy_name)
        logger.debug("Routing query to strategy '%s': %s", strategy_name, query[:80])
        return await strategy.retrieve(query, **kwargs)

    @property
    def current_strategy_name(self) -> str:
        """Return the name of the currently configured strategy."""
        return self._config.rag_strategy
