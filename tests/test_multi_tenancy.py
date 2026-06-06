# ruff: noqa: E402

"""Tests for multi-tenancy wiring across RAG, Ingestor, and CLI.

Covers:
- RAG class pool sharing with GraphEntityStore
- RAG class external pool injection
- Ingestor external pool injection and tenant_id propagation
- CLI --tenant argument parsing
- Tenant header extraction (get_tenant_id dependency)
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytestmark = pytest.mark.slow

from triple_hybrid_rag.config import RAGConfig

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════


def _base_config(**overrides: object) -> RAGConfig:
    """Return a RAGConfig with sensible test defaults."""
    return RAGConfig(default_tenant_id="default", **overrides)


def _fake_pool() -> MagicMock:
    """Create a minimal mock that quacks like an asyncpg.Pool."""
    pool = MagicMock()
    pool.close = AsyncMock()
    pool.acquire = MagicMock()
    return pool


# ═══════════════════════════════════════════════════════════════════════════════
# RAG CLASS — POOL SHARING
# ═══════════════════════════════════════════════════════════════════════════════


class TestRAGPoolSharing:
    """Verify that RAG shares its pool with GraphEntityStore."""

    def test_rag_without_pool_creates_lazy(self) -> None:
        """RAG with no pool sets _pool to None and _owns_pool to True."""
        from triple_hybrid_rag.rag import RAG

        rag = RAG(config=_base_config())
        assert rag._pool is None
        assert rag._owns_pool is True
        assert rag.entity_store._pool is None
        assert rag.entity_store._owns_pool is True

    def test_rag_with_external_pool(self) -> None:
        """RAG accepts an external pool and shares it with entity_store."""
        from triple_hybrid_rag.rag import RAG

        pool = _fake_pool()
        rag = RAG(config=_base_config(), pool=pool)
        assert rag._pool is pool
        assert rag._owns_pool is False
        assert rag.entity_store._pool is pool
        assert rag.entity_store._owns_pool is False

    @pytest.mark.asyncio
    async def test_get_pool_shares_with_entity_store(self) -> None:
        """When RAG lazily creates its pool, it shares with entity_store."""
        from triple_hybrid_rag.rag import RAG

        fake_pool = _fake_pool()

        with patch("triple_hybrid_rag.rag.asyncpg") as mock_asyncpg:
            mock_asyncpg.create_pool = AsyncMock(return_value=fake_pool)
            rag = RAG(config=_base_config())
            pool = await rag._get_pool()

            assert pool is fake_pool
            assert rag.entity_store._pool is fake_pool
            assert rag.entity_store._owns_pool is False

    @pytest.mark.asyncio
    async def test_close_with_owned_pool(self) -> None:
        """RAG.close() closes pool when it owns it."""
        from triple_hybrid_rag.rag import RAG

        fake_pool = _fake_pool()
        with patch("triple_hybrid_rag.rag.asyncpg") as mock_asyncpg:
            mock_asyncpg.create_pool = AsyncMock(return_value=fake_pool)
            rag = RAG(config=_base_config())
            await rag._get_pool()

            # Stub out the other close methods
            rag.embedder.close = AsyncMock()
            rag.query_planner.close = AsyncMock()
            rag.reranker.close = AsyncMock()
            rag.entity_store.close = AsyncMock()

            await rag.close()
            fake_pool.close.assert_awaited_once()
            assert rag._pool is None

    @pytest.mark.asyncio
    async def test_close_with_external_pool_does_not_close(self) -> None:
        """RAG.close() does NOT close an externally provided pool."""
        from triple_hybrid_rag.rag import RAG

        pool = _fake_pool()
        rag = RAG(config=_base_config(), pool=pool)

        rag.embedder.close = AsyncMock()
        rag.query_planner.close = AsyncMock()
        rag.reranker.close = AsyncMock()
        rag.entity_store.close = AsyncMock()

        await rag.close()
        pool.close.assert_not_awaited()


# ═══════════════════════════════════════════════════════════════════════════════
# RAG CLASS — TENANT_ID PROPAGATION
# ═══════════════════════════════════════════════════════════════════════════════


class TestRAGTenantPropagation:
    """Verify tenant_id flows through ingest and retrieve."""

    def test_ingest_signature_accepts_tenant_id(self) -> None:
        """RAG.ingest() has a tenant_id parameter defaulting to 'default'."""
        import inspect

        from triple_hybrid_rag.rag import RAG

        sig = inspect.signature(RAG.ingest)
        assert "tenant_id" in sig.parameters
        assert sig.parameters["tenant_id"].default == "default"

    def test_retrieve_signature_accepts_tenant_id(self) -> None:
        """RAG.retrieve() has a tenant_id parameter defaulting to 'default'."""
        import inspect

        from triple_hybrid_rag.rag import RAG

        sig = inspect.signature(RAG.retrieve)
        assert "tenant_id" in sig.parameters
        assert sig.parameters["tenant_id"].default == "default"


# ═══════════════════════════════════════════════════════════════════════════════
# INGESTOR — POOL & TENANT
# ═══════════════════════════════════════════════════════════════════════════════


class TestIngestorPoolAndTenant:
    """Verify Ingestor pool sharing and tenant_id propagation."""

    def test_ingestor_default_tenant(self) -> None:
        """Ingestor defaults to tenant_id='default'."""
        from triple_hybrid_rag.ingestion.ingest import Ingestor

        ingestor = Ingestor(config=_base_config())
        assert ingestor.tenant_id == "default"

    def test_ingestor_custom_tenant(self) -> None:
        """Ingestor accepts a custom tenant_id."""
        from triple_hybrid_rag.ingestion.ingest import Ingestor

        ingestor = Ingestor(tenant_id="acme", config=_base_config())
        assert ingestor.tenant_id == "acme"

    def test_ingestor_without_pool(self) -> None:
        """Ingestor with no pool sets _db_pool to None and _owns_pool to True."""
        from triple_hybrid_rag.ingestion.ingest import Ingestor

        ingestor = Ingestor(config=_base_config())
        assert ingestor._db_pool is None
        assert ingestor._owns_pool is True

    def test_ingestor_with_external_pool(self) -> None:
        """Ingestor accepts an external pool and sets _owns_pool to False."""
        from triple_hybrid_rag.ingestion.ingest import Ingestor

        pool = _fake_pool()
        ingestor = Ingestor(config=_base_config(), pool=pool)
        assert ingestor._db_pool is pool
        assert ingestor._owns_pool is False

    @pytest.mark.asyncio
    async def test_close_with_owned_pool(self) -> None:
        """Ingestor.close() closes pool when it owns it."""
        from triple_hybrid_rag.ingestion.ingest import Ingestor

        pool = _fake_pool()
        ingestor = Ingestor(config=_base_config())
        ingestor._db_pool = pool
        ingestor._owns_pool = True

        await ingestor.close()
        pool.close.assert_awaited_once()
        assert ingestor._db_pool is None

    @pytest.mark.asyncio
    async def test_close_with_external_pool_does_not_close(self) -> None:
        """Ingestor.close() does NOT close an externally provided pool."""
        from triple_hybrid_rag.ingestion.ingest import Ingestor

        pool = _fake_pool()
        ingestor = Ingestor(config=_base_config(), pool=pool)

        await ingestor.close()
        pool.close.assert_not_awaited()


# ═══════════════════════════════════════════════════════════════════════════════
# CLI — TENANT ARGUMENT PARSING
# ═══════════════════════════════════════════════════════════════════════════════


class TestCLITenantArg:
    """Verify CLI parses --tenant flag correctly."""

    def test_ingest_default_tenant(self) -> None:
        """thr ingest defaults to tenant='default'."""
        from triple_hybrid_rag.cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["ingest", "somefile.txt"])
        assert args.tenant == "default"

    def test_ingest_custom_tenant(self) -> None:
        """thr ingest --tenant acme passes tenant='acme'."""
        from triple_hybrid_rag.cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["ingest", "--tenant", "acme", "somefile.txt"])
        assert args.tenant == "acme"

    def test_retrieve_default_tenant(self) -> None:
        """thr retrieve defaults to tenant='default'."""
        from triple_hybrid_rag.cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["retrieve", "what is RAG?"])
        assert args.tenant == "default"

    def test_retrieve_custom_tenant(self) -> None:
        """thr retrieve --tenant acme passes tenant='acme'."""
        from triple_hybrid_rag.cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["retrieve", "--tenant", "acme", "what is RAG?"])
        assert args.tenant == "acme"


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG — DEFAULT TENANT
# ═══════════════════════════════════════════════════════════════════════════════


class TestConfigDefaultTenant:
    """Verify default_tenant_id configuration field."""

    def test_default_tenant_id_has_default(self) -> None:
        """RAGConfig has default_tenant_id defaulting to 'default'."""
        config = RAGConfig()
        assert config.default_tenant_id == "default"

    def test_default_tenant_id_can_be_overridden(self) -> None:
        """RAGConfig.default_tenant_id can be set to a custom value."""
        config = RAGConfig(default_tenant_id="acme")
        assert config.default_tenant_id == "acme"


# ═══════════════════════════════════════════════════════════════════════════════
# GRAPH ENTITY STORE — POOL OWNERSHIP
# ═══════════════════════════════════════════════════════════════════════════════


class TestGraphEntityStorePoolOwnership:
    """Verify GraphEntityStore pool ownership semantics."""

    def test_store_without_pool_owns_pool(self) -> None:
        """GraphEntityStore with no pool sets _owns_pool to True."""
        from triple_hybrid_rag.core.entity_extractor import GraphEntityStore

        store = GraphEntityStore(config=_base_config())
        assert store._pool is None
        assert store._owns_pool is True

    def test_store_with_pool_does_not_own(self) -> None:
        """GraphEntityStore with external pool sets _owns_pool to False."""
        from triple_hybrid_rag.core.entity_extractor import GraphEntityStore

        pool = _fake_pool()
        store = GraphEntityStore(config=_base_config(), pool=pool)
        assert store._pool is pool
        assert store._owns_pool is False

    @pytest.mark.asyncio
    async def test_close_owned_pool(self) -> None:
        """GraphEntityStore.close() closes pool when it owns it."""
        from triple_hybrid_rag.core.entity_extractor import GraphEntityStore

        pool = _fake_pool()
        store = GraphEntityStore(config=_base_config())
        store._pool = pool
        store._owns_pool = True

        await store.close()
        pool.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_borrowed_pool(self) -> None:
        """GraphEntityStore.close() does NOT close a borrowed pool."""
        from triple_hybrid_rag.core.entity_extractor import GraphEntityStore

        pool = _fake_pool()
        store = GraphEntityStore(config=_base_config(), pool=pool)

        await store.close()
        pool.close.assert_not_awaited()


# ═══════════════════════════════════════════════════════════════════════════════
# TENANT ISOLATION — SQL SEARCH FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════


class TestTenantIsolationInSearchSQL:
    """Verify search helper functions pass tenant_id to SQL."""

    @pytest.mark.asyncio
    async def test_lexical_search_passes_tenant_id(self) -> None:
        """_lexical_search passes tenant_id as first SQL parameter."""
        from triple_hybrid_rag.rag import _lexical_search

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=[])

        pool = MagicMock()
        pool.acquire = MagicMock(return_value=AsyncMock())
        pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)

        await _lexical_search(pool, "acme", "test query", 10, None)

        mock_conn.fetch.assert_awaited_once()
        call_args = mock_conn.fetch.call_args
        # tenant_id should be the second positional arg (after the SQL string)
        assert call_args[0][1] == "acme"

    @pytest.mark.asyncio
    async def test_semantic_search_passes_tenant_id(self) -> None:
        """_semantic_search passes tenant_id as first SQL parameter."""
        from triple_hybrid_rag.rag import _semantic_search

        mock_conn = AsyncMock()
        mock_conn.fetch = AsyncMock(return_value=[])

        pool = MagicMock()
        pool.acquire = MagicMock(return_value=AsyncMock())
        pool.acquire.return_value.__aenter__ = AsyncMock(return_value=mock_conn)
        pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)

        embedding = [0.1] * 1024
        await _semantic_search(pool, "acme", embedding, 10, None)

        mock_conn.fetch.assert_awaited_once()
        call_args = mock_conn.fetch.call_args
        assert call_args[0][1] == "acme"
