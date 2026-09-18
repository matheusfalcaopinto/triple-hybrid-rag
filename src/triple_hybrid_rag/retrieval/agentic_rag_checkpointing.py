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

import logging
from base64 import urlsafe_b64encode
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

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
            self._store[key] = self._store[key][-self._max_checkpoints :]

    async def get_latest(self, session_id: str, thread_id: str) -> LangGraphCheckpoint | None:
        """Return the most recent checkpoint for a session/thread pair."""
        key = self._key(session_id, thread_id)
        checkpoints = self._store.get(key, [])
        return checkpoints[-1] if checkpoints else None

    async def get_all(self, session_id: str, thread_id: str) -> list[LangGraphCheckpoint]:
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


class LangGraphPostgresCheckpointStore:
    """LangGraph PostgresSaver-backed checkpoint store.

    The store assumes LangGraph's checkpoint tables already exist. It never
    calls ``PostgresSaver.setup()``; schema creation remains an explicit
    migration/deployment action owned outside runtime startup.
    """

    def __init__(
        self,
        connection_string: str,
        *,
        checkpoint_ns: str = "agentic_rag",
        tenant_id: str = "default",
        schema: str | None = "thr_langgraph",
    ) -> None:
        if not connection_string:
            raise ValueError("connection_string is required")
        self.connection_string = connection_string
        self.checkpoint_ns = checkpoint_ns
        self.tenant_id = tenant_id
        self.schema = schema

    @classmethod
    def from_config(
        cls,
        config: RAGConfig | None = None,
        *,
        checkpoint_ns: str = "agentic_rag",
        tenant_id: str = "default",
        schema: str | None = "thr_langgraph",
        database_url: str | None = None,
    ) -> LangGraphPostgresCheckpointStore:
        settings = config or get_settings()
        return cls(
            database_url or str(settings.database_url),
            checkpoint_ns=checkpoint_ns,
            tenant_id=tenant_id,
            schema=schema,
        )

    async def put(self, checkpoint: LangGraphCheckpoint) -> None:
        saver_cls = _load_postgres_saver()
        runnable_config = _runnable_config(
            self.tenant_id,
            checkpoint.session_id,
            checkpoint.thread_id,
            self.checkpoint_ns,
        )
        agent_state_version = str(checkpoint.step_index + 1)
        langgraph_checkpoint = {
            "v": 4,
            "id": checkpoint.checkpoint_id,
            "ts": checkpoint.created_at,
            "channel_values": {"agent_state": checkpoint.to_dict()},
            "channel_versions": {"agent_state": agent_state_version},
            "versions_seen": {},
            "pending_sends": [],
        }
        metadata = {
            "source": "agentic_rag",
            "session_id": checkpoint.session_id,
            "thread_id": checkpoint.thread_id,
            "step": checkpoint.step_index,
            "tools_used": list(checkpoint.tools_used),
            **checkpoint.metadata,
        }
        with _postgres_saver(
            saver_cls,
            self.connection_string,
            schema=self.schema,
            tenant_id=self.tenant_id,
        ) as saver:
            saver.put(
                runnable_config,
                langgraph_checkpoint,
                metadata,
                {"agent_state": agent_state_version},
            )

    async def get_latest(self, session_id: str, thread_id: str) -> LangGraphCheckpoint | None:
        checkpoints = await self.get_all(session_id, thread_id)
        return checkpoints[-1] if checkpoints else None

    async def get_all(self, session_id: str, thread_id: str) -> list[LangGraphCheckpoint]:
        saver_cls = _load_postgres_saver()
        with _postgres_saver(
            saver_cls,
            self.connection_string,
            schema=self.schema,
            tenant_id=self.tenant_id,
        ) as saver:
            tuples = list(
                saver.list(
                    _runnable_config(
                        self.tenant_id,
                        session_id,
                        thread_id,
                        self.checkpoint_ns,
                    )
                )
            )
        checkpoints = [
            checkpoint
            for item in tuples
            if (checkpoint := _checkpoint_from_langgraph_tuple(item)) is not None
        ]
        checkpoints.sort(key=lambda item: (item.step_index, item.created_at, item.checkpoint_id))
        return checkpoints

    async def delete_thread(self, session_id: str, thread_id: str) -> None:
        saver_cls = _load_postgres_saver()
        with _postgres_saver(
            saver_cls,
            self.connection_string,
            schema=self.schema,
            tenant_id=self.tenant_id,
        ) as saver:
            saver.delete_thread(_langgraph_thread_id(self.tenant_id, session_id, thread_id))

    async def delete_session(self, session_id: str) -> None:
        psycopg = _load_psycopg()
        with _checkpoint_connection(
            psycopg,
            self.connection_string,
            schema=self.schema,
            tenant_id=self.tenant_id,
        ) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM checkpoint_writes WHERE thread_id LIKE %s",
                    (_langgraph_session_prefix(self.tenant_id, session_id),),
                )
                cur.execute(
                    "DELETE FROM checkpoint_blobs WHERE thread_id LIKE %s",
                    (_langgraph_session_prefix(self.tenant_id, session_id),),
                )
                cur.execute(
                    "DELETE FROM checkpoints WHERE thread_id LIKE %s",
                    (_langgraph_session_prefix(self.tenant_id, session_id),),
                )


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
        store: MemoryCheckpointStore | LangGraphPostgresCheckpointStore | None = None,
        session_id: str | None = None,
    ) -> None:
        self._config = config or get_settings()
        self._store = store or MemoryCheckpointStore()
        self._session_id_value = session_id or str(uuid4())

    @property
    def enabled(self) -> bool:
        """Return whether checkpointing is enabled via config flag."""
        return bool(getattr(self._config, "rag_agentic_rag_checkpointing_enabled", False))

    @property
    def _session_id(self) -> str:
        return self._session_id_value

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

    async def load(self, thread_id: str) -> LangGraphCheckpoint | None:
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

    async def load_all(self, thread_id: str) -> list[LangGraphCheckpoint]:
        """Load all checkpoints for the given thread, oldest first.

        Returns an empty list if checkpointing is disabled.
        """
        if not self.enabled:
            return []
        return await self._store.get_all(self._session_id, thread_id)

    async def delete_thread(self, thread_id: str) -> None:
        """Delete all checkpoints for a thread."""
        await self._store.delete_thread(self._session_id, thread_id)

    async def resume_state(self, thread_id: str) -> dict[str, Any]:
        """Return the agent state from the latest checkpoint, or an empty dict.

        Convenience for: ``(await manager.load(thread_id)).agent_state``.
        """
        checkpoint = await self.load(thread_id)
        return checkpoint.agent_state if checkpoint else {}

    async def step_count(self, thread_id: str) -> int:
        """Return the number of steps saved for the thread."""
        checkpoint = await self.load(thread_id)
        return checkpoint.step_index + 1 if checkpoint else 0


def _load_postgres_saver() -> Any:
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
    except ImportError as exc:
        raise RuntimeError(
            "langgraph-checkpoint-postgres is required for PostgreSQL checkpointing; "
            "install triple-hybrid-rag[agents]"
        ) from exc
    return PostgresSaver


def _load_psycopg() -> Any:
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "psycopg is required for PostgreSQL checkpoint cleanup; "
            "install triple-hybrid-rag[agents]"
        ) from exc
    return psycopg


@contextmanager
def _postgres_saver(
    saver_cls: Any,
    connection_string: str,
    *,
    schema: str | None,
    tenant_id: str,
) -> Iterator[Any]:
    psycopg = _load_psycopg()
    with _checkpoint_connection(
        psycopg,
        connection_string,
        schema=schema,
        tenant_id=tenant_id,
    ) as conn:
        saver = saver_cls(conn)
        yield saver


@contextmanager
def _checkpoint_connection(
    psycopg: Any,
    connection_string: str,
    *,
    schema: str | None,
    tenant_id: str,
) -> Iterator[Any]:
    from psycopg.rows import dict_row

    with psycopg.connect(
        connection_string,
        autocommit=True,
        prepare_threshold=0,
        row_factory=dict_row,
    ) as conn:
        with conn.transaction():
            _validate_checkpoint_runtime_role(conn)
            with conn.cursor() as cur:
                if schema:
                    cur.execute(f"SET LOCAL search_path = {_quote_pg_ident(schema)}, public")
                cur.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
            yield conn


def _validate_checkpoint_runtime_role(conn: Any) -> None:
    row = conn.execute(
        """
        SELECT r.rolsuper OR r.rolbypassrls OR EXISTS (
            SELECT 1
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'thr_langgraph'
              AND c.relrowsecurity
              AND pg_has_role(current_user, c.relowner, 'MEMBER')
        ) AS unsafe
        FROM pg_roles r
        WHERE r.rolname = current_user
        """
    ).fetchone()
    if row is None:
        raise RuntimeError("could not validate checkpoint runtime database role")
    unsafe = bool(row["unsafe"] if isinstance(row, Mapping) else row[0])
    if unsafe:
        raise RuntimeError(
            "LangGraph checkpoint store requires a runtime database role without "
            "superuser, BYPASSRLS or checkpoint table-owner membership"
        )


def _quote_pg_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _langgraph_thread_id(tenant_id: str, session_id: str, thread_id: str) -> str:
    return (
        f"lg:{_encode_id_part(tenant_id)}:"
        f"{_encode_id_part(session_id)}:{_encode_id_part(thread_id)}"
    )


def _langgraph_session_prefix(tenant_id: str, session_id: str) -> str:
    return f"lg:{_encode_id_part(tenant_id)}:{_encode_id_part(session_id)}:%"


def _encode_id_part(value: str) -> str:
    return urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")


def _runnable_config(
    tenant_id: str,
    session_id: str,
    thread_id: str,
    checkpoint_ns: str,
) -> dict[str, Any]:
    return {
        "configurable": {
            "thread_id": _langgraph_thread_id(tenant_id, session_id, thread_id),
            "checkpoint_ns": checkpoint_ns,
        }
    }


def _checkpoint_from_langgraph_tuple(value: Any) -> LangGraphCheckpoint | None:
    if value is None:
        return None
    checkpoint = getattr(value, "checkpoint", None)
    if checkpoint is None and isinstance(value, Mapping):
        checkpoint = value.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        return None
    channel_values = checkpoint.get("channel_values")
    if not isinstance(channel_values, Mapping):
        return None
    agent_state = channel_values.get("agent_state")
    if isinstance(agent_state, LangGraphCheckpoint):
        return agent_state
    if isinstance(agent_state, Mapping):
        return LangGraphCheckpoint.from_dict(dict(agent_state))
    return None
