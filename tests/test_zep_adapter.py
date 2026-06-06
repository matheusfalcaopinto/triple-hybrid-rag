"""Tests for the Zep Cloud episodic memory adapter.

Uses mocked Zep Cloud SDK — no real API calls, no network, no Docker.
Verifies that ZepAdapter correctly wraps the zep_cloud.AsyncZep client
and that its behaviour is consistent (parity within tolerance) with what
a well-behaved episodic memory store should provide.
"""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.memory.zep_adapter import ZepAdapter

# --------------------------------------------------------------------------- #
#  Fixtures — mock the entire zep_cloud package and enable the adapter
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _mock_zep_cloud_and_enable_adapter() -> None:
    """Install a fake ``zep_cloud`` module and mark the adapter as available.

    Runs before every test so each test starts with a clean mock slate.
    """
    import triple_hybrid_rag.memory.zep_adapter as mod

    # 1.  Bypass the module-level import check.
    mod._ZEP_CLOUD_AVAILABLE = True  # noqa: SLF001

    # 2.  Seed sys.modules so the lazy import inside the adapter works.
    mock_mod = MagicMock()
    mock_mod.AsyncZep = MagicMock()
    sys.modules["zep_cloud"] = mock_mod

    yield

    # 3.  Clean up so other tests are not polluted.
    sys.modules.pop("zep_cloud", None)


@pytest.fixture
def zep_config() -> RAGConfig:
    """Return a config with Zep Cloud enabled and an API key set."""
    return RAGConfig(
        _env_file=None,
        rag_zep_enabled=True,
        rag_zep_api_key="test-key-123",
        rag_zep_api_url="https://api.zep.ai/api/v1",
    )


@pytest.fixture
def mock_async_zep() -> MagicMock:
    """Return a mock ``AsyncZep`` instance wired to the fake module."""
    client = MagicMock()
    client.thread = MagicMock()
    client.thread.create = AsyncMock()
    client.thread.add_messages = AsyncMock()
    client.thread.delete = AsyncMock()
    client.graph = MagicMock()
    client.graph.search = AsyncMock()
    client.close = AsyncMock()

    # Make the module-level zep_cloud.AsyncZep constructor return this mock.
    import zep_cloud  # type: ignore[import-untyped]  # our seeded fake

    zep_cloud.AsyncZep.return_value = client  # type: ignore[attr-defined]

    return client


# --------------------------------------------------------------------------- #
#  1.  Construction & configuration guards
# --------------------------------------------------------------------------- #


async def test_adapter_raises_when_disabled() -> None:
    """Adapter raises RuntimeError when rag_zep_enabled is False."""
    config = RAGConfig(_env_file=None, rag_zep_enabled=False)
    adapter = ZepAdapter(config=config)

    with pytest.raises(RuntimeError, match="disabled"):
        await adapter.store_episode("s1", [{"role": "user", "content": "hi"}])


async def test_adapter_raises_when_api_key_missing() -> None:
    """Adapter raises ValueError when rag_zep_api_key is empty."""
    config = RAGConfig(_env_file=None, rag_zep_enabled=True, rag_zep_api_key="")
    adapter = ZepAdapter(config=config)

    with pytest.raises(ValueError, match="api_key"):
        await adapter.store_episode("s1", [{"role": "user", "content": "hi"}])


async def test_adapter_raises_when_sdk_not_installed() -> None:
    """Adapter raises ImportError when zep_cloud package is unavailable."""
    import triple_hybrid_rag.memory.zep_adapter as mod

    saved = mod._ZEP_CLOUD_AVAILABLE  # noqa: SLF001
    mod._ZEP_CLOUD_AVAILABLE = False  # noqa: SLF001
    try:
        config = RAGConfig(_env_file=None, rag_zep_enabled=True, rag_zep_api_key="k")
        adapter = ZepAdapter(config=config)
        with pytest.raises(ImportError, match="zep_cloud"):
            await adapter.store_episode("s1", [{"role": "user", "content": "hi"}])
    finally:
        mod._ZEP_CLOUD_AVAILABLE = saved  # noqa: SLF001


# --------------------------------------------------------------------------- #
#  2.  store_episode
# --------------------------------------------------------------------------- #


async def test_store_episode_creates_thread_and_adds_messages(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """store_episode creates a Zep thread and adds messages."""
    adapter = ZepAdapter(config=zep_config)

    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]

    result = await adapter.store_episode(
        session_id="session-1",
        messages=messages,
        user_id="user-1",
    )

    mock_async_zep.thread.create.assert_awaited_once_with(
        thread_id="session-1",
        user_id="user-1",
    )

    # Verify add_messages was called with proper Message objects
    mock_async_zep.thread.add_messages.assert_awaited_once()
    call_kwargs = mock_async_zep.thread.add_messages.call_args[1]
    assert call_kwargs["thread_id"] == "session-1"
    assert len(call_kwargs["messages"]) == 2

    assert result == {"session_id": "session-1", "messages_count": 2}


async def test_store_episode_skips_user_id_when_none(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """store_episode does not create a thread when user_id is omitted."""
    adapter = ZepAdapter(config=zep_config)

    await adapter.store_episode(
        session_id="session-2",
        messages=[{"role": "user", "content": "hi"}],
    )

    mock_async_zep.thread.create.assert_not_awaited()
    mock_async_zep.thread.add_messages.assert_awaited_once()


async def test_store_episode_tolerates_existing_thread(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """store_episode does not crash if thread already exists."""
    mock_async_zep.thread.create.side_effect = Exception("already exists")

    adapter = ZepAdapter(config=zep_config)

    await adapter.store_episode(
        session_id="session-3",
        messages=[{"role": "user", "content": "hi"}],
        user_id="user-1",
    )

    mock_async_zep.thread.add_messages.assert_awaited_once()


# --------------------------------------------------------------------------- #
#  3.  search_episodes
# --------------------------------------------------------------------------- #


async def test_search_episodes_returns_results(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """search_episodes delegates to graph.search and maps results."""
    # Build a fake response with a ``results`` iterable.
    fake_edge = MagicMock()
    fake_edge.session_id = "s-1"
    fake_edge.fact = "User likes Python"
    fake_edge.score = 0.92

    mock_async_zep.graph.search.return_value = MagicMock(
        results=[fake_edge],
    )

    adapter = ZepAdapter(config=zep_config)
    results = await adapter.search_episodes("Python", limit=5)

    mock_async_zep.graph.search.assert_awaited_once_with(
        query="Python",
        limit=5,
    )
    assert len(results) == 1
    assert results[0]["session_id"] == "s-1"
    assert results[0]["content"] == "User likes Python"
    assert results[0]["score"] == 0.92


async def test_search_episodes_returns_empty_list_when_no_results(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """search_episodes returns an empty list when no results exist."""
    mock_async_zep.graph.search.return_value = MagicMock(results=None)

    adapter = ZepAdapter(config=zep_config)
    results = await adapter.search_episodes("nothing", limit=10)

    assert results == []


async def test_search_episodes_clamps_limit(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """search_episodes clamps limit to 50 (Zep API cap)."""
    mock_async_zep.graph.search.return_value = MagicMock(results=None)

    adapter = ZepAdapter(config=zep_config)
    await adapter.search_episodes("test", limit=999)

    call_kwargs = mock_async_zep.graph.search.call_args[1]
    assert call_kwargs["limit"] == 50


# --------------------------------------------------------------------------- #
#  4.  delete_session
# --------------------------------------------------------------------------- #


async def test_delete_session_calls_thread_delete(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """delete_session delegates to thread.delete."""
    adapter = ZepAdapter(config=zep_config)
    await adapter.delete_session("session-to-delete")

    mock_async_zep.thread.delete.assert_awaited_once_with(
        thread_id="session-to-delete",
    )


# --------------------------------------------------------------------------- #
#  5.  close / resource cleanup
# --------------------------------------------------------------------------- #


async def test_close_calls_client_close(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """close() delegates to the underlying client close."""
    adapter = ZepAdapter(config=zep_config)

    # Trigger client initialisation
    await adapter.store_episode("s", [{"role": "user", "content": "hi"}])
    await adapter.close()

    mock_async_zep.close.assert_awaited_once()


async def test_close_is_idempotent_when_no_client(
    zep_config: RAGConfig,
) -> None:
    """close() is a no-op when the client was never initialised."""
    adapter = ZepAdapter(config=zep_config)
    # Should not raise
    await adapter.close()


# --------------------------------------------------------------------------- #
#  6.  Parity — verify the adapter is well-behaved as a memory store
# --------------------------------------------------------------------------- #


async def test_parity_round_trip(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """Parity: store and search return consistent results for the same data.

    This simulates what a SQLite-backed store would do: store episodes
    and verify they can be retrieved with matching content.
    """
    adapter = ZepAdapter(config=zep_config)

    messages = [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
    ]

    # Act 1 — store
    store_result = await adapter.store_episode(
        session_id="parity-session",
        messages=messages,
        user_id="parity-user",
    )
    assert store_result["messages_count"] == 2

    # Act 2 — search (mocked to return what we stored)
    fake_edge = MagicMock()
    fake_edge.session_id = "parity-session"
    fake_edge.fact = "The capital of France is Paris."
    fake_edge.score = 0.95
    mock_async_zep.graph.search.return_value = MagicMock(results=[fake_edge])

    results = await adapter.search_episodes("France capital", limit=5)
    assert len(results) >= 1
    assert results[0]["content"] == "The capital of France is Paris."
    assert results[0]["score"] == pytest.approx(0.95, abs=1e-3)

    # Act 3 — delete
    await adapter.delete_session("parity-session")
    mock_async_zep.thread.delete.assert_awaited_with(thread_id="parity-session")


async def test_parity_sqlite_like_contract(
    zep_config: RAGConfig,
    mock_async_zep: MagicMock,
) -> None:
    """Parity: adapter behaves like a well-typed SQLite-backed store.

    Non-goals — this adapter:
    - MUST NOT make network calls (mocked)
    - MUST accept standard message dicts
    - MUST return structured dicts for results
    - MUST handle deletion gracefully
    - MUST NOT require the real zep_cloud package to be importable
      (tested earlier via the SDK-not-installed scenario)
    """
    adapter = ZepAdapter(config=zep_config)

    # The adapter should accept clean message dicts
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is RAG?"},
    ]

    result = await adapter.store_episode("contract-test", messages)
    assert "session_id" in result
    assert "messages_count" in result
    assert result["messages_count"] == 2

    # Searching with an empty result set should return []
    mock_async_zep.graph.search.return_value = MagicMock(results=None)
    empty = await adapter.search_episodes("nonexistent", limit=10)
    assert empty == []

    # Deletion should not raise
    await adapter.delete_session("contract-test")
