"""
LangGraph Checkpointing for Agentic RAG

Persists agent state across multi-turn interactions using LangGraph's
checkpoint system. Gated behind ``rag_agentic_rag_checkpointing_enabled``.

Provides:
- LangGraphCheckpointManager: manages per-session checkpoints
- LangGraphCheckpoint: serializable agent state snapshot
- CheckpointStore: pluggable backend (in-memory / SQL)
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Optional
from uuid import UUID, uuid4

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA TYPES
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class LangGraphCheckpoint:
    """Serializable snapshot of agentic RAG state at a checkpoint boundary."""

    checkpoint_id: str
    session_id: str
    thread_id: str
    step_index: int
    agent_state: dict[str, Any]
    tools_used: list[str]
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible checkpoint representation."""
        return {
            "checkpoint_id": self.checkpoint_id,
            "session_id": self.session_id,
            "thread_id": self.thread_id,
            "step_index": self.step_index,
            "agent_state": self.agent_state,
            "tools_used": self.tools_used,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LangGraphCheckpoint:
        """Deserialise a checkpoint from a dictionary."""
        return cls(
            checkpoint_id=data["checkpoint_id"],
            session_id=data["session_id"],
            thread_id=data["thread_id"],
            step_index=data["step_index"],
            agent_state=data.get("agent_state", {}),
            tools_used=data.get("tools_used", []),
            created_at=data.get("created_at", ""),
            metadata=data.get("metadata", {}),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT STORE (pluggable backend)
# ═══════════════════════════════════════════════════════════════════════════════


class MemoryCheckpointStore:
    """In-memory checkpoint store. Suitable for single-process use.

    Not suitable for distributed deployments — use SQL-backed stores
    for horizontal scaling.
    """

    def __init__(self, max_checkpoints_per_thread: int = 100) -> None:
        self._store: dict[str, list[LangGraphCheckpoint]] = {}
        self._max_checkpoints = max_checkpoints_per_thread

    def _key(self, session_id: str, thread_id: str) -> str:
        return f"{session_id}:{thread_id}"

    async def put(self, checkpoint: LangGraphCheckpoint) -> None:
        """Persist a checkpoint.

        Enforces a per-thread checkpoint cap, evicting the oldest entry
        when the limit is exceeded.
        """
        key = self._key(checkpoint.session_id, checkpoint.thread_id)
        if key not in self._store:
            self._store[key] = []
        self._store[key].append(checkpoint)
        if len(self._store[key]) > self._max_checkpoints:
            self._store[key] = self._store[key][-self._max_checkpoints:]

    async def get_latest(
        self, session_id: str, thread_id: str
    ) -> LangGraphCheckpoint | None:
        """Return the most recent checkpoint for a session/thread pair."""
        key = self._key(session_id, thread_id)
        checkpoints = self._store.get(key, [])
        return checkpoints[-1] if checkpoints else None

    async def get_all(
        self, session_id: str, thread_id: str
    ) -> list[LangGraphCheckpoint]:
        """Return all checkpoints for a session/thread pair, oldest first."""
        key = self._key(session_id, thread_id)
        return list(self._store.get(key, []))

    async def delete_thread(self, session_id: str, thread_id: str) -> None:
        """Remove all checkpoints for a session/thread pair."""
        key = self._key(session_id, thread_id)
        self._store.pop(key, None)

    async def delete_session(self, session_id: str) -> None:
        """Remove all checkpoints for a session across all threads."""
        prefix = f"{session_id}:"
        keys_to_remove = [k for k in self._store if k.startswith(prefix)]
        for key in keys_to_remove:
            self._store.pop(key, None)


# ═══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT MANAGER
# ═══════════════════════════════════════════════════════════════════════════════


class LangGraphCheckpointManager:
    """Manages agentic RAG checkpoints across multi-turn interactions.

    Gated behind ``rag_agentic_rag_checkpointing_enabled``.
    When disabled, all operations are no-ops that return safe defaults.

    Usage::

        manager = LangGraphCheckpointManager(config=settings)
        await manager.save(thread_id="t1", agent_state={"history": [...]})
        previous = await manager.load(thread_id="t1")
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        store: MemoryCheckpointStore | None = None,
    ) -> None:
        self._config = config or get_settings()
        self._store = store or MemoryCheckpointStore()

    @property
    def enabled(self) -> bool:
        """Return whether checkpointing is enabled via config flag."""
        return bool(
            getattr(self._config, "rag_agentic_rag_checkpointing_enabled", False)
        )

    @property
    def _session_id(self) -> str:
        return str(uuid4())  # per-manager-instance session

    async def save(
        self,
        thread_id: str,
        agent_state: dict[str, Any],
        *,
        step_index: int = 0,
        tools_used: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LangGraphCheckpoint | None:
        """Save an agent state checkpoint for the given thread.

        Returns the saved checkpoint, or ``None`` if checkpointing is disabled.
        """
        if not self.enabled:
            logger.debug("Checkpointing disabled; save is a no-op")
            return None

        checkpoint = LangGraphCheckpoint(
            checkpoint_id=str(uuid4()),
            session_id=self._session_id,
            thread_id=thread_id,
            step_index=step_index,
            agent_state=agent_state,
            tools_used=tools_used or [],
            metadata=metadata or {},
        )

        await self._store.put(checkpoint)
        logger.debug(
            "Saved checkpoint %s for thread %s (step %d)",
            checkpoint.checkpoint_id,
            thread_id,
            step_index,
        )
        return checkpoint

    async def load(
        self, thread_id: str
    ) -> LangGraphCheckpoint | None:
        """Load the most recent checkpoint for the given thread.

        Returns ``None`` if no checkpoint exists or if checkpointing is disabled.
        """
        if not self.enabled:
            logger.debug("Checkpointing disabled; load returns None")
            return None

        checkpoint = await self._store.get_latest(self._session_id, thread_id)
        if checkpoint is not None:
            logger.debug(
                "Loaded checkpoint %s for thread %s (step %d)",
                checkpoint.checkpoint_id,
                thread_id,
                checkpoint.step_index,
            )
        return checkpoint

    async def load_all(
        self, thread_id: str
    ) -> list[LangGraphCheckpoint]:
        """Load all checkpoints for the given thread, oldest first.

        Returns an empty list if checkpointing is disabled.
        """
        if not self.enabled:
            return []
        return await self._store.get_all(self._session_id, thread_id)

    async def delete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints for a thread."""
        await self._store.delete_thread(self._session_id, thread_id)

    async def resume_state(
        self, thread_id: str
    ) -> dict[str, Any]:
        """Return the agent state from the latest checkpoint, or an empty dict.

        Convenience for: ``(await manager.load(thread_id)).agent_state``.
        """
        checkpoint = await self.load(thread_id)
        return checkpoint.agent_state if checkpoint else {}

    async def step_count(self, thread_id: str) -> int:
        """Return the number of steps saved for the thread."""
        checkpoint = await self.load(thread_id)
        return checkpoint.step_index + 1 if checkpoint else 0
