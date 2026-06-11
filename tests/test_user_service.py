"""Tests for UserService CRUD with TDD — RED phase."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest

from triple_hybrid_rag.auth.models import User
from triple_hybrid_rag.auth.user_service import UserService

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

NOW = datetime(2025, 1, 1, tzinfo=UTC)
USER_ID = "550e8400-e29b-41d4-a716-446655440001"


def _make_pool() -> MagicMock:
    """Build a fake asyncpg.Pool with async methods.

    fetchrow defaults to ``None`` (no record found) so that
    tests without explicit mocks receive a "not found" result.
    """
    pool = MagicMock()
    pool.fetchrow = AsyncMock(return_value=None)
    pool.fetch = AsyncMock()
    pool.fetchval = AsyncMock()
    pool.execute = AsyncMock()
    return pool


def _make_record(
    user_id: str = USER_ID,
    email: str = "test@example.com",
    password_hash: str = "$2b$12$hashedvaluehere",
    display_name: str | None = None,
    is_admin: bool = False,
    password_changed_at: datetime | None = None,
) -> MagicMock:
    """Build a fake asyncpg.Record-like dict-access object."""
    data: dict[str, object] = {
        "id": user_id,
        "email": email,
        "password_hash": password_hash,
        "display_name": display_name,
        "is_admin": is_admin,
        "password_changed_at": password_changed_at or NOW,
        "created_at": NOW,
        "updated_at": NOW,
    }
    rec = MagicMock()
    rec.__getitem__ = lambda self, key: data[key]
    return rec


# ═══════════════════════════════════════════════════════════════════════════════
# CREATE USER
# ═══════════════════════════════════════════════════════════════════════════════


class TestCreateUser:
    """Tests for UserService.create_user."""

    async def test_create_user(self):
        """create_user returns a User with hashed password and correct fields."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record(
            user_id=USER_ID,
            email="new@example.com",
            password_hash="$2b$12$somehash",
            display_name="Alice",
            is_admin=False,
        )
        svc = UserService(pool)

        user = await svc.create_user(
            email="new@example.com",
            password="strong-password-99",
            display_name="Alice",
        )

        assert isinstance(user, User)
        assert user.id == USER_ID
        assert user.email == "new@example.com"
        assert user.display_name == "Alice"
        assert user.is_admin is False
        assert user.password_hash.startswith("$2b$12$")
        assert user.created_at == NOW
        assert user.updated_at == NOW
        # Verify the password was hashed (not stored in plaintext)
        pool.fetchrow.assert_awaited_once()
        call_sql = pool.fetchrow.call_args[0][0]
        assert "password_hash" in call_sql
        # The password argument to SQL should be the bcrypt hash, not plaintext
        call_args = pool.fetchrow.call_args[0][1:]
        # At least one arg should start with $2b$12$ (the bcrypt hash)
        has_hash_arg = any(
            isinstance(a, str) and a.startswith("$2b$12$") for a in call_args
        )
        assert has_hash_arg, "Password was not hashed before passing to SQL"

    async def test_create_user_with_weak_password_raises(self):
        """create_user raises ValueError for passwords shorter than minimum."""
        pool = _make_pool()
        svc = UserService(pool)

        with pytest.raises(ValueError, match="at least"):
            await svc.create_user(
                email="bad@example.com",
                password="ab" * 2,  # 4 chars < PASSWORD_MIN_LENGTH (8)
            )

        # pool.fetchrow should NOT have been called
        pool.fetchrow.assert_not_called()

    async def test_create_duplicate_email_raises(self):
        """create_user raises ValueError on UNIQUE(email) violation."""
        pool = _make_pool()
        pool.fetchrow.side_effect = asyncpg.UniqueViolationError(
            'duplicate key value violates unique constraint "rag_users_email_key"'
        )
        svc = UserService(pool)

        with pytest.raises(ValueError, match="already exists"):
            await svc.create_user(
                email="existing@example.com",
                password="strong-password-99",
            )


# ═══════════════════════════════════════════════════════════════════════════════
# GET USER
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetUserByEmail:
    """Tests for UserService.get_user_by_email."""

    async def test_returns_user_when_found(self):
        """get_user_by_email returns a User when the email matches."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record(
            user_id=USER_ID,
            email="found@example.com",
        )
        svc = UserService(pool)

        user = await svc.get_user_by_email("found@example.com")

        assert user is not None
        assert user.email == "found@example.com"
        assert user.id == USER_ID
        pool.fetchrow.assert_awaited_once()

    async def test_returns_none_when_not_found(self):
        """get_user_by_email returns None for unknown email."""
        pool = _make_pool()
        pool.fetchrow.return_value = None
        svc = UserService(pool)

        user = await svc.get_user_by_email("unknown@example.com")

        assert user is None


class TestGetUserById:
    """Tests for UserService.get_user_by_id."""

    async def test_returns_user_when_found(self):
        """get_user_by_id returns a User when the ID matches."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record(
            user_id=USER_ID,
            email="byid@example.com",
        )
        svc = UserService(pool)

        user = await svc.get_user_by_id(USER_ID)

        assert user is not None
        assert user.id == USER_ID
        pool.fetchrow.assert_awaited_once()

    async def test_returns_none_when_not_found(self):
        """get_user_by_id returns None for unknown ID."""
        pool = _make_pool()
        pool.fetchrow.return_value = None
        svc = UserService(pool)

        user = await svc.get_user_by_id("nonexistent-id")

        assert user is None


# ═══════════════════════════════════════════════════════════════════════════════
# LIST USERS
# ═══════════════════════════════════════════════════════════════════════════════


class TestListUsers:
    """Tests for UserService.list_users."""

    async def test_returns_all_users(self):
        """list_users returns all users ordered by email."""
        pool = _make_pool()
        pool.fetch.return_value = [
            _make_record(user_id="id1", email="alice@example.com"),
            _make_record(user_id="id2", email="bob@example.com"),
        ]
        svc = UserService(pool)

        users = await svc.list_users()

        assert len(users) == 2
        assert users[0].email == "alice@example.com"
        assert users[1].email == "bob@example.com"
        pool.fetch.assert_awaited_once()


# ═══════════════════════════════════════════════════════════════════════════════
# PROMOTE / DEMOTE
# ═══════════════════════════════════════════════════════════════════════════════


class TestPromoteDemoteAdmin:
    """Tests for UserService.promote_to_admin and demote_from_admin."""

    async def test_promote_sets_is_admin_true(self):
        """promote_to_admin sets is_admin=True and returns updated User."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record(
            user_id=USER_ID,
            email="user@example.com",
            is_admin=True,
        )
        pool.fetchval.return_value = 2  # count_admins returns 2 (not the only admin)
        svc = UserService(pool)

        user = await svc.promote_to_admin(USER_ID)

        assert user.is_admin is True
        pool.fetchrow.assert_awaited_once()

    async def test_demote_sets_is_admin_false(self):
        """demote_from_admin sets is_admin=False when other admins exist."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_record(
            user_id=USER_ID,
            email="admin@example.com",
            is_admin=False,
        )
        pool.fetchval.return_value = 2  # Other admins exist
        svc = UserService(pool)

        user = await svc.demote_from_admin(USER_ID)

        assert user.is_admin is False
        pool.fetchrow.assert_awaited_once()

    async def test_cannot_demote_last_admin(self):
        """demote_from_admin raises ValueError when user is the only admin."""
        pool = _make_pool()
        pool.fetchval.return_value = 1  # Only 1 admin
        # We still mock fetchrow for the row-to-user conversion that happens
        # before the guard check
        svc = UserService(pool)

        with pytest.raises(ValueError, match="last admin"):
            await svc.demote_from_admin(USER_ID)

    async def test_demote_non_admin_raises(self):
        """demote_from_admin raises ValueError when user is not an admin."""
        pool = _make_pool()
        pool.fetchval.return_value = 2  # Sufficient other admins
        svc = UserService(pool)

        with pytest.raises(ValueError, match="not an admin"):
            await svc.demote_from_admin(USER_ID)


# ═══════════════════════════════════════════════════════════════════════════════
# CHANGE PASSWORD
# ═══════════════════════════════════════════════════════════════════════════════


class TestChangePassword:
    """Tests for UserService.change_password."""

    async def test_change_password_updates_hash_and_timestamp(self):
        """change_password updates password_hash and password_changed_at."""
        pool = _make_pool()
        svc = UserService(pool)

        await svc.change_password(USER_ID, "new-strong-password")

        pool.execute.assert_awaited_once()
        call_sql = pool.execute.call_args[0][0]
        call_args = pool.execute.call_args[0][1:]
        assert "password_hash" in call_sql
        assert "password_changed_at" in call_sql
        # Verify the new password was hashed
        has_hash_arg = any(
            isinstance(a, str) and a.startswith("$2b$12$") for a in call_args
        )
        assert has_hash_arg, "Password was not hashed before passing to SQL"

    async def test_change_password_validates_strength(self):
        """change_password raises ValueError for weak passwords."""
        pool = _make_pool()
        svc = UserService(pool)

        with pytest.raises(ValueError, match="at least"):
            await svc.change_password(USER_ID, "short")

        pool.execute.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════════════
# DELETE USER
# ═══════════════════════════════════════════════════════════════════════════════


class TestDeleteUser:
    """Tests for UserService.delete_user."""

    async def test_delete_user_cascades_memberships(self):
        """delete_user removes the user (memberships cascade via FK)."""
        pool = _make_pool()
        pool.execute.return_value = "DELETE 1"
        svc = UserService(pool)

        await svc.delete_user(USER_ID)

        pool.execute.assert_awaited_once()
        call_sql = pool.execute.call_args[0][0]
        assert "DELETE FROM rag_users" in call_sql


# ═══════════════════════════════════════════════════════════════════════════════
# COUNT ADMINS
# ═══════════════════════════════════════════════════════════════════════════════


class TestCountAdmins:
    """Tests for UserService.count_admins."""

    async def test_returns_zero_when_no_admins(self):
        """count_admins returns 0 when no admin users exist."""
        pool = _make_pool()
        pool.fetchval.return_value = 0
        svc = UserService(pool)

        count = await svc.count_admins()

        assert count == 0
        pool.fetchval.assert_awaited_once()

    async def test_returns_correct_count(self):
        """count_admins returns the correct count of admin users."""
        pool = _make_pool()
        pool.fetchval.return_value = 3
        svc = UserService(pool)

        count = await svc.count_admins()

        assert count == 3
