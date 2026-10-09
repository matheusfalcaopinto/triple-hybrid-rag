"""Test configuration and fixtures."""

from collections.abc import AsyncGenerator
from uuid import uuid4

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from control_plane.app import _migration_head, app
from control_plane.auth.login_limiter import login_rate_limiter
from control_plane.db.models.base import Base
from control_plane.db.session import (
    ControlPlaneSession,
    close_db,
    get_engine,
    get_session,
    init_db,
)

# Test database URL - use SQLite for testing
TEST_DATABASE_URL_TEMPLATE = "sqlite+aiosqlite:///{path}"


@pytest.fixture(autouse=True)
def reset_global_login_rate_limiter() -> None:
    """Keep process-memory login throttles isolated between tests."""
    login_rate_limiter.reset_memory()


@pytest_asyncio.fixture(scope="function")
async def test_engine(tmp_path):
    """Create test database engine."""
    await init_db(TEST_DATABASE_URL_TEMPLATE.format(path=tmp_path / "control-plane-test.db"))
    engine = get_engine()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        await conn.execute(
            text("INSERT INTO alembic_version (version_num) VALUES (:version_num)"),
            {"version_num": _migration_head()},
        )

    yield engine

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

    await close_db()


@pytest_asyncio.fixture
async def db_session(test_engine) -> AsyncGenerator[AsyncSession, None]:
    """Create a test database session."""
    async_session_factory = async_sessionmaker(
        test_engine,
        class_=ControlPlaneSession,
        expire_on_commit=False,
    )

    async with async_session_factory() as session:
        yield session
        await session.rollback()


@pytest.fixture
def test_app(db_session: AsyncSession) -> FastAPI:
    """Create test FastAPI application."""

    async def override_get_session():
        yield db_session

    app.dependency_overrides[get_session] = override_get_session

    yield app

    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def client(test_app: FastAPI) -> AsyncGenerator[AsyncClient, None]:
    """Create test HTTP client."""
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
def user_id() -> str:
    """Generate a random user ID."""
    return str(uuid4())


@pytest.fixture
def establishment_id() -> str:
    """Generate a random establishment ID."""
    return str(uuid4())


@pytest.fixture
def auth_headers(user_id: str) -> dict[str, str]:
    """Generate auth headers for testing.

    Note: In real tests, this would create a proper JWT token.
    """
    from control_plane.auth.jwt import create_access_token

    token = create_access_token(
        data={"sub": user_id},
        expires_delta=None,
    )
    return {"Authorization": f"Bearer {token}"}
