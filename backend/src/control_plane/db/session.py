"""Database session management."""

import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import event
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from control_plane.config import settings

logger = logging.getLogger(__name__)

# Engine and session factory
_engine: AsyncEngine | None = None
_async_session_factory: async_sessionmaker["ControlPlaneSession"] | None = None

PostCommitCallback = Callable[[], Awaitable[None]]


class ControlPlaneSession(AsyncSession):
    """Async session with best-effort after-commit callbacks."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._post_commit_callbacks: list[PostCommitCallback] = []

    def add_post_commit_callback(self, callback: PostCommitCallback) -> None:
        """Queue an async callback to run only after a successful commit."""
        self._post_commit_callbacks.append(callback)

    async def commit(self) -> None:
        """Commit then run queued callbacks without masking commit success."""
        await super().commit()
        await self._drain_post_commit_callbacks()

    async def rollback(self) -> None:
        """Rollback and discard callbacks attached to the rolled-back unit."""
        self._post_commit_callbacks.clear()
        await super().rollback()

    async def _drain_post_commit_callbacks(self) -> None:
        callbacks = self._post_commit_callbacks
        self._post_commit_callbacks = []
        for callback in callbacks:
            try:
                await callback()
            except Exception as exc:
                logger.warning("Post-commit callback failed: %s", type(exc).__name__)


def add_post_commit_callback(session: AsyncSession, callback: PostCommitCallback) -> None:
    """Queue a callback on sessions created by this module.

    Test-local plain AsyncSession instances run the callback inline at commit
    time only if callers use ControlPlaneSession. Other sessions fail loudly so
    transactional publish behavior is not silently bypassed.
    """
    add_callback = getattr(session, "add_post_commit_callback", None)
    if not callable(add_callback):
        raise TypeError("session does not support post-commit callbacks")
    add_callback(callback)


async def init_db(database_url: str | None = None) -> None:
    """Initialize the database engine and session factory."""
    global _engine, _async_session_factory

    url = database_url or settings.database_url
    engine_kwargs: dict[str, Any] = {
        "echo": settings.db_echo,
    }
    if not url.startswith("sqlite"):
        engine_kwargs.update(
            {
                "pool_size": settings.db_pool_size,
                "max_overflow": settings.db_max_overflow,
            }
        )

    _engine = create_async_engine(
        url,
        **engine_kwargs,
    )

    if _engine.dialect.name == "sqlite":
        # Legacy sqlite3 skips BEGIN for SELECT/SAVEPOINT, letting a released
        # first savepoint survive outer rollback. Own BEGIN on Python 3.11 too.
        @event.listens_for(_engine.sync_engine, "connect")
        def _sqlite_connect(dbapi_connection: Any, _connection_record: object) -> None:
            dbapi_connection.isolation_level = None

        @event.listens_for(_engine.sync_engine, "begin")
        def _sqlite_begin(connection: Connection) -> None:
            connection.exec_driver_sql("BEGIN")

    _async_session_factory = async_sessionmaker(
        bind=_engine,
        class_=ControlPlaneSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def close_db() -> None:
    """Close the database engine."""
    global _engine, _async_session_factory

    if _engine:
        await _engine.dispose()
        _engine = None
        _async_session_factory = None


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Get an async database session."""
    if _async_session_factory is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")

    async with _async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


@asynccontextmanager
async def session_context() -> AsyncGenerator[AsyncSession, None]:
    """Open an async database session for non-request workers."""
    if _async_session_factory is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")

    async with _async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def get_session_factory() -> async_sessionmaker[ControlPlaneSession]:
    """Get the configured async session factory."""
    if _async_session_factory is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return _async_session_factory


def get_engine() -> AsyncEngine:
    """Get the database engine."""
    if _engine is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return _engine
