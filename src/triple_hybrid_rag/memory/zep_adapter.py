"""Zep Cloud episodic memory adapter.

Provides a ZepAdapter that wraps the Zep Cloud Python SDK for storing,
searching, and deleting episodic memories (sessions/threads). The adapter
is disabled by default and uses optional dependency detection via
``importlib.util.find_spec("zep_cloud")``.

Requirements (optional):
    - zep-cloud (https://pypi.org/project/zep-cloud/)
"""

from __future__ import annotations

import importlib.util
import logging
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)

_ZEP_CLOUD_AVAILABLE: bool = importlib.util.find_spec("zep_cloud") is not None


class ZepAdapter:
    """Episodic memory adapter backed by Zep Cloud.

    Maps session-based episodic memory onto Zep Cloud threads. Each
    ``session_id`` corresponds to a Zep thread; messages are stored as
    thread messages, searches query the Zep knowledge graph, and
    deletion removes the entire thread.

    Args:
        config: Optional RAG configuration. Defaults to ``get_settings()``.
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or get_settings()
        self._client: Any = None

    async def _ensure_client(self) -> Any:
        """Lazy-initialize the Zep Cloud async client.

        Returns:
            An initialized ``AsyncZep`` client instance.

        Raises:
            ImportError: The ``zep_cloud`` package is not installed.
            RuntimeError: The adapter is disabled via config.
            ValueError: The API URL or API key is not configured.
        """
        if self._client is not None:
            return self._client

        if not _ZEP_CLOUD_AVAILABLE:
            raise ImportError(
                "The zep_cloud package is not installed. Install it with: pip install zep-cloud"
            )

        if not self.config.rag_zep_enabled:
            raise RuntimeError(
                "Zep Cloud adapter is disabled via configuration (rag_zep_enabled=False)"
            )

        if not self.config.rag_zep_api_key:
            raise ValueError("rag_zep_api_key is not configured")

        import zep_cloud  # type: ignore[import-untyped]

        self._client = zep_cloud.AsyncZep(
            api_key=self.config.rag_zep_api_key,
            base_url=self.config.rag_zep_api_url or None,
        )
        return self._client

    async def store_episode(
        self,
        session_id: str,
        messages: list[dict[str, str]],
        *,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Store conversation messages as an episodic memory in Zep Cloud.

        Creates the thread (if it does not yet exist) and appends the
        provided messages.

        Args:
            session_id: Unique session / thread identifier.
            messages: List of message dicts, each with ``role`` and
                ``content`` keys (e.g. ``{"role": "user", "content": "..."}``).
            user_id: Optional Zep user ID to associate with the thread.

        Returns:
            A dict with the API response (contains added messages metadata).
        """
        client = await self._ensure_client()

        import zep_cloud as zep

        if user_id:
            try:
                await client.thread.create(thread_id=session_id, user_id=user_id)
            except Exception:
                logger.debug("Thread %s may already exist, continuing", session_id)

        zep_messages = [
            zep.Message(content=msg["content"], role=msg.get("role", "user")) for msg in messages
        ]

        await client.thread.add_messages(
            thread_id=session_id,
            messages=zep_messages,
        )
        return {"session_id": session_id, "messages_count": len(messages)}

    async def search_episodes(
        self,
        query: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search episodic memories across sessions.

        Delegates to the Zep Cloud graph search endpoint, which
        performs hybrid (semantic + keyword) search over all graph data
        including episodic memory.

        Args:
            query: Natural-language search query.
            limit: Maximum number of results to return (default 10).

        Returns:
            A list of result dicts, each containing at minimum
            ``session_id``, ``content``, and ``score``.
        """
        client = await self._ensure_client()

        response = await client.graph.search(
            query=query,
            limit=min(limit, 50),
        )

        results: list[dict[str, Any]] = []
        if not response or not response.results:
            return results

        for edge in response.results:
            results.append(
                {
                    "session_id": getattr(edge, "session_id", ""),
                    "content": getattr(edge, "fact", "") or getattr(edge, "content", ""),
                    "score": getattr(edge, "score", 0.0),
                }
            )
        return results

    async def delete_session(self, session_id: str) -> None:
        """Delete an episodic memory session from Zep Cloud.

        Args:
            session_id: The session / thread identifier to delete.
        """
        client = await self._ensure_client()
        await client.thread.delete(thread_id=session_id)

    async def close(self) -> None:
        """Close the underlying HTTP client if it was initialized."""
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:
                logger.debug("Error closing Zep client", exc_info=True)


__all__ = [
    "ZepAdapter",
]
