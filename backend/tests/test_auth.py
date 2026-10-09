"""Unit tests for authentication module."""

from datetime import timedelta

import pytest
from fastapi.security import HTTPAuthorizationCredentials
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.auth.deps import get_current_user, get_current_user_establishment
from control_plane.auth.jwt import (
    create_access_token,
    create_refresh_token,
    get_password_hash,
    verify_password,
    verify_token,
)
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User


def _auth_headers(user_id: str) -> dict[str, str]:
    token = create_access_token(data={"sub": user_id}, expires_delta=None)
    return {"Authorization": f"Bearer {token}"}


class TestPasswordHashing:
    """Test password hashing functions."""

    def test_password_hash_and_verify(self):
        """Test that password hashing and verification works."""
        password = "secure_password_123"
        hashed = get_password_hash(password)

        assert hashed != password
        assert verify_password(password, hashed)

    def test_wrong_password_fails(self):
        """Test that wrong password fails verification."""
        password = "secure_password_123"
        hashed = get_password_hash(password)

        assert not verify_password("wrong_password", hashed)

    def test_different_hashes_for_same_password(self):
        """Test that same password produces different hashes (salting)."""
        password = "secure_password_123"
        hash1 = get_password_hash(password)
        hash2 = get_password_hash(password)

        assert hash1 != hash2
        assert verify_password(password, hash1)
        assert verify_password(password, hash2)


class TestTokenCreation:
    """Test JWT token creation."""

    def test_create_access_token(self):
        """Test access token creation."""
        user_id = "test-user-id"
        token = create_access_token(data={"sub": user_id})

        assert token is not None
        assert isinstance(token, str)
        assert len(token) > 0

    def test_create_refresh_token(self):
        """Test refresh token creation."""
        user_id = "test-user-id"
        token = create_refresh_token(data={"sub": user_id})

        assert token is not None
        assert isinstance(token, str)

    def test_access_token_with_custom_expiry(self):
        """Test token with custom expiration."""
        user_id = "test-user-id"
        token = create_access_token(
            data={"sub": user_id},
            expires_delta=timedelta(hours=2),
        )

        assert token is not None


class TestTokenVerification:
    """Test JWT token verification."""

    def test_verify_valid_token(self):
        """Test verifying a valid token."""
        user_id = "test-user-id"
        token = create_access_token(data={"sub": user_id})

        payload = verify_token(token)

        assert payload is not None
        assert payload.get("sub") == user_id

    def test_verify_token_with_additional_claims(self):
        """Test token with additional claims."""
        data = {
            "sub": "test-user-id",
            "email": "test@example.com",
            "role": "admin",
        }
        token = create_access_token(data=data)

        payload = verify_token(token)

        assert payload.get("sub") == "test-user-id"
        assert payload.get("email") == "test@example.com"
        assert payload.get("role") == "admin"

    def test_verify_invalid_token_returns_none(self):
        """Test that invalid token returns None."""
        payload = verify_token("invalid-token")

        assert payload is None

    def test_refresh_token_is_not_accepted_as_access_token(self):
        """Test that refresh tokens are rejected by access-token verification."""
        token = create_refresh_token(data={"sub": "user-id"})

        payload = verify_token(token)

        assert payload is None

    def test_verify_tampered_token_returns_none(self):
        """Test that tampered token returns None."""
        token = create_access_token(data={"sub": "user-id"})

        # Tamper with the token
        tampered = token[:-5] + "xxxxx"

        payload = verify_token(tampered)

        assert payload is None


@pytest.mark.asyncio
async def test_current_user_eager_loads_membership_establishment(
    db_session: AsyncSession,
) -> None:
    """Current-user loading supports /auth/me membership names outside lazy IO."""
    db_session.add(Establishment(id="est-auth", name="Auth Clinic"))
    user = User(
        id="user-auth",
        email="auth@example.com",
        hashed_password="hash",
        display_name="Auth User",
        is_active=True,
        is_superuser=False,
    )
    db_session.add(user)
    db_session.add(
        EstablishmentUser(
            id="member-auth",
            user_id=user.id,
            establishment_id="est-auth",
            role="operator",
        )
    )
    await db_session.flush()

    loaded = await get_current_user(
        HTTPAuthorizationCredentials(
            scheme="Bearer",
            credentials=create_access_token({"sub": user.id}),
        ),
        db_session,
    )

    assert loaded.memberships[0].establishment is not None
    assert loaded.memberships[0].establishment.name == "Auth Clinic"


@pytest.mark.asyncio
async def test_me_response_exposes_normal_user_superuser_flag_false(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    db_session.add(Establishment(id="est-me-normal", name="Me Normal Clinic"))
    user = User(
        id="user-me-normal",
        email="me-normal@example.com",
        hashed_password="hash",
        display_name="Me Normal User",
        is_active=True,
        is_superuser=False,
        default_establishment_id="est-me-normal",
    )
    db_session.add(user)
    db_session.add(
        EstablishmentUser(
            id="member-me-normal",
            user_id=user.id,
            establishment_id="est-me-normal",
            role="operator",
        )
    )
    await db_session.flush()

    response = await client.get("/api/v1/auth/me", headers=_auth_headers(user.id))

    assert response.status_code == 200
    assert response.json()["user"]["is_superuser"] is False


@pytest.mark.asyncio
async def test_me_response_exposes_superuser_flag_true(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    user = User(
        id="user-me-superuser",
        email="me-superuser@example.com",
        hashed_password="hash",
        display_name="Me Superuser",
        is_active=True,
        is_superuser=True,
    )
    db_session.add(user)
    await db_session.flush()

    response = await client.get("/api/v1/auth/me", headers=_auth_headers(user.id))

    assert response.status_code == 200
    assert response.json()["user"]["is_superuser"] is True


@pytest.mark.asyncio
async def test_current_user_establishment_prefers_default_membership() -> None:
    user = User(
        id="user-default-auth",
        email="default@example.com",
        hashed_password="hash",
        display_name="Default User",
        default_establishment_id="est-default",
        is_active=True,
        is_superuser=False,
    )
    user.memberships = [
        EstablishmentUser(
            id="member-first-auth",
            user_id=user.id,
            establishment_id="est-first",
            role="operator",
        ),
        EstablishmentUser(
            id="member-default-auth",
            user_id=user.id,
            establishment_id="est-default",
            role="operator",
        ),
    ]

    _, establishment_id = await get_current_user_establishment(user)

    assert establishment_id == "est-default"
