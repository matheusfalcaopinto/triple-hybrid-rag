"""Tests for MembershipService — tenant membership management.

TDD: RED phase — all tests expected to fail until MembershipService is implemented.
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from triple_hybrid_rag.auth.membership_service import MembershipService
from triple_hybrid_rag.auth.models import User

# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

NOW = datetime(2025, 1, 1, tzinfo=UTC)

OWNER_ID = "00000000-0000-0000-0000-00000000aaaa"
MEMBER_ID = "00000000-0000-0000-0000-00000000bbbb"
NEW_USER_ID = "00000000-0000-0000-0000-00000000cccc"
TENANT_ID = "acme"


def _make_pool() -> MagicMock:
    """Build a fake asyncpg.Pool with async methods."""
    pool = MagicMock()
    pool.fetchrow = AsyncMock()
    pool.fetch = AsyncMock()
    pool.execute = AsyncMock()
    pool.fetchval = AsyncMock()

    acquire_context = MagicMock()
    acquire_context.__aenter__ = AsyncMock(return_value=pool)
    acquire_context.__aexit__ = AsyncMock(return_value=None)
    pool.acquire = MagicMock(return_value=acquire_context)

    transaction_context = MagicMock()
    transaction_context.__aenter__ = AsyncMock(return_value=None)
    transaction_context.__aexit__ = AsyncMock(return_value=None)
    pool.transaction = MagicMock(return_value=transaction_context)
    return pool


def _make_membership_record(
    user_id: str = MEMBER_ID,
    tenant_id: str = TENANT_ID,
    role: str = "member",
    joined_at: datetime = NOW,
) -> MagicMock:
    """Build a fake asyncpg.Record for rag_user_tenant_memberships."""
    data: dict[str, object] = {
        "user_id": user_id,
        "tenant_id": tenant_id,
        "role": role,
        "joined_at": joined_at,
    }

    def _getitem(_self: object, key: str) -> object:  # noqa: ARG001
        return data[key]

    rec = MagicMock()
    rec.__getitem__ = _getitem
    rec.get = data.get
    return rec


def _make_user(user_id: str = MEMBER_ID, email: str = "test@example.com") -> User:
    """Build a User for test fixtures."""
    return User(
        id=user_id,
        email=email,
        password_hash="$2b$12$...",
        display_name="Test User",
    )


def _make_mock_user_service() -> MagicMock:
    """Build a fake UserService."""
    svc = MagicMock()
    svc.get_user_by_email = AsyncMock()
    svc.get_user_by_id = AsyncMock()
    return svc


def _make_service(
    pool: MagicMock | None = None,
    user_svc: MagicMock | None = None,
) -> MembershipService:
    """Build a MembershipService with fakes."""
    if pool is None:
        pool = _make_pool()
    return MembershipService(pool, user_service=user_svc)


# ═══════════════════════════════════════════════════════════════════════════════
# TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestAddMember:
    """Tests for MembershipService.add_member."""

    async def test_add_member(self):
        """Owner adds a new member — returns TenantMembership."""
        pool = _make_pool()
        user_svc = _make_mock_user_service()
        new_user = _make_user(NEW_USER_ID, "new@example.com")

        # First fetchrow: owner check
        pool.fetchrow.side_effect = [
            _make_membership_record(OWNER_ID, role="owner"),  # owner check
            _make_membership_record(NEW_USER_ID, role="member"),  # INSERT RETURNING
        ]
        user_svc.get_user_by_email.return_value = new_user

        svc = _make_service(pool, user_svc)

        result = await svc.add_member(TENANT_ID, "new@example.com", OWNER_ID)

        assert result.user_id == NEW_USER_ID
        assert result.tenant_id == TENANT_ID
        assert result.role == "member"
        assert pool.fetchrow.call_count == 2
        user_svc.get_user_by_email.assert_awaited_once_with("new@example.com")

    async def test_non_owner_cannot_add_member(self):
        """A non-owner trying to add a member raises PermissionError."""
        pool = _make_pool()
        user_svc = _make_mock_user_service()
        # added_by is a member, not owner
        pool.fetchrow.return_value = _make_membership_record(MEMBER_ID, role="member")

        svc = _make_service(pool, user_svc)

        with pytest.raises(PermissionError, match="Only owners can add members"):
            await svc.add_member(TENANT_ID, "new@example.com", MEMBER_ID)

    async def test_add_member_by_non_member(self):
        """A user who is not a member at all raises PermissionError."""
        pool = _make_pool()
        user_svc = _make_mock_user_service()
        pool.fetchrow.return_value = None  # not a member

        svc = _make_service(pool, user_svc)

        with pytest.raises(PermissionError, match="Only owners can add members"):
            await svc.add_member(
                TENANT_ID, "new@example.com", "00000000-0000-0000-0000-00000000dddd"
            )

    async def test_add_duplicate_member_is_idempotent(self):
        """Adding an existing member is idempotent (ON CONFLICT DO NOTHING)."""
        pool = _make_pool()
        user_svc = _make_mock_user_service()
        existing_user = _make_user(MEMBER_ID, "existing@example.com")

        # First fetchrow: owner check
        # Second fetchrow: INSERT RETURNING → None (conflict)
        # Third fetchrow: SELECT existing
        pool.fetchrow.side_effect = [
            _make_membership_record(OWNER_ID, role="owner"),  # owner check
            None,  # INSERT conflict — no row returned
            _make_membership_record(MEMBER_ID, role="member"),  # SELECT existing
        ]
        user_svc.get_user_by_email.return_value = existing_user

        svc = _make_service(pool, user_svc)

        result = await svc.add_member(TENANT_ID, "existing@example.com", OWNER_ID)

        assert result.user_id == MEMBER_ID
        assert result.role == "member"
        # Should have called: owner check, INSERT (conflict), SELECT existing
        assert pool.fetchrow.call_count == 3

    async def test_add_member_user_not_found(self):
        """If the target email does not match any user, raise ValueError."""
        pool = _make_pool()
        user_svc = _make_mock_user_service()
        pool.fetchrow.return_value = _make_membership_record(OWNER_ID, role="owner")
        user_svc.get_user_by_email.return_value = None

        svc = _make_service(pool, user_svc)

        with pytest.raises(ValueError, match="not found"):
            await svc.add_member(TENANT_ID, "nonexistent@example.com", OWNER_ID)


class TestRemoveMember:
    """Tests for MembershipService.remove_member."""

    async def test_remove_member(self):
        """Owner removes a member — DELETE executed."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_membership_record(OWNER_ID, role="owner")
        # Count owners returns 2 (not last owner)
        pool.fetchval.return_value = 2

        svc = _make_service(pool)

        await svc.remove_member(TENANT_ID, MEMBER_ID, OWNER_ID)

        pool.execute.assert_awaited_once()
        call_args = pool.execute.call_args[0]
        assert "DELETE FROM rag_user_tenant_memberships" in call_args[0]

    async def test_user_can_remove_themselves(self):
        """A member can remove themselves (leave tenant)."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_membership_record(MEMBER_ID, role="member")
        pool.fetchval.return_value = 2

        svc = _make_service(pool)

        await svc.remove_member(TENANT_ID, MEMBER_ID, MEMBER_ID)

        pool.execute.assert_awaited_once()

    async def test_cannot_remove_last_owner(self):
        """Removing the last owner of a tenant raises ValueError."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_membership_record(OWNER_ID, role="owner")
        pool.fetchval.return_value = 1  # only 1 owner

        svc = _make_service(pool)

        with pytest.raises(ValueError, match="Cannot remove the last owner"):
            await svc.remove_member(TENANT_ID, OWNER_ID, OWNER_ID)

    async def test_non_owner_cannot_remove_others(self):
        """A non-owner cannot remove another member."""
        pool = _make_pool()
        # removed_by is a regular member
        pool.fetchrow.return_value = _make_membership_record(MEMBER_ID, role="member")

        svc = _make_service(pool)

        with pytest.raises(PermissionError):
            await svc.remove_member(TENANT_ID, NEW_USER_ID, MEMBER_ID)

    async def test_remove_nonexistent_member(self):
        """Removing a user who is not a member is a no-op."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_membership_record(OWNER_ID, role="owner")
        pool.fetchval.return_value = 2
        # execute returns "DELETE 0" — no error

        svc = _make_service(pool)

        await svc.remove_member(TENANT_ID, "00000000-0000-0000-0000-00000000dddd", OWNER_ID)

        pool.execute.assert_awaited_once()


class TestListMembers:
    """Tests for MembershipService.list_members."""

    async def test_list_members(self):
        """Returns all members with roles."""
        pool = _make_pool()
        user_svc = _make_mock_user_service()

        # First fetchrow: membership check for requesting user
        pool.fetchrow.return_value = _make_membership_record(MEMBER_ID, role="member")

        # fetch: list of memberships
        records = [
            _make_membership_record(OWNER_ID, role="owner"),
            _make_membership_record(MEMBER_ID, role="member"),
        ]
        pool.fetch.return_value = records

        # get_user_by_id returns a User for each
        owner_user = _make_user(OWNER_ID, "owner@example.com")
        member_user = _make_user(MEMBER_ID, "member@example.com")
        user_svc.get_user_by_id.side_effect = [owner_user, member_user]

        svc = _make_service(pool, user_svc)

        result = await svc.list_members(TENANT_ID, MEMBER_ID)

        assert len(result) == 2
        assert result[0][0].id == OWNER_ID
        assert result[0][1] == "owner"
        assert result[1][0].id == MEMBER_ID
        assert result[1][1] == "member"
        assert user_svc.get_user_by_id.call_count == 2

    async def test_non_member_cannot_list_members(self):
        """A non-member cannot list tenant members."""
        pool = _make_pool()
        pool.fetchrow.return_value = None  # requesting user not a member

        svc = _make_service(pool)

        with pytest.raises(PermissionError, match="not a member"):
            await svc.list_members(TENANT_ID, "00000000-0000-0000-0000-00000000dddd")


class TestQueries:
    """Tests for MembershipService query helpers."""

    async def test_get_user_role_owner(self):
        """get_user_role returns 'owner' for an owner."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_membership_record(OWNER_ID, role="owner")

        svc = _make_service(pool)

        role = await svc.get_user_role(TENANT_ID, OWNER_ID)
        assert role == "owner"

    async def test_get_user_role_none(self):
        """get_user_role returns None for a non-member."""
        pool = _make_pool()
        pool.fetchrow.return_value = None

        svc = _make_service(pool)

        role = await svc.get_user_role(TENANT_ID, "00000000-0000-0000-0000-00000000dddd")
        assert role is None

    async def test_is_member(self):
        """is_member returns True for a member."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_membership_record(MEMBER_ID, role="member")

        svc = _make_service(pool)

        assert await svc.is_member(TENANT_ID, MEMBER_ID) is True

    async def test_is_not_member(self):
        """is_member returns False for a non-member."""
        pool = _make_pool()
        pool.fetchrow.return_value = None

        svc = _make_service(pool)

        assert await svc.is_member(TENANT_ID, "00000000-0000-0000-0000-00000000dddd") is False

    async def test_is_owner(self):
        """is_owner returns True for an owner."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_membership_record(OWNER_ID, role="owner")

        svc = _make_service(pool)

        assert await svc.is_owner(TENANT_ID, OWNER_ID) is True

    async def test_is_not_owner(self):
        """is_owner returns False for a regular member."""
        pool = _make_pool()
        pool.fetchrow.return_value = _make_membership_record(MEMBER_ID, role="member")

        svc = _make_service(pool)

        assert await svc.is_owner(TENANT_ID, MEMBER_ID) is False

    async def test_count_members(self):
        """count_members returns the member count."""
        pool = _make_pool()
        pool.fetchval.return_value = 5

        svc = _make_service(pool)

        count = await svc.count_members(TENANT_ID)
        assert count == 5
        pool.fetchval.assert_awaited_once()
