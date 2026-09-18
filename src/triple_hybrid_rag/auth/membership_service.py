"""
MembershipService — Tenant membership management.

Manages ``rag_user_tenant_memberships`` rows with owner-authorization checks:
add, remove, list, and query helpers.
"""

from __future__ import annotations

import logging
from inspect import isawaitable
from typing import Literal, cast

import asyncpg

from triple_hybrid_rag.auth.models import TenantMembership, User
from triple_hybrid_rag.auth.user_service import UserService

logger = logging.getLogger(__name__)


class MembershipService:
    """Manage tenant memberships with role-based access control.

    Args:
        pool: asyncpg connection pool.
        user_service: Optional pre-built UserService.  Created from *pool* if not
            supplied (useful for test injection).
    """

    def __init__(
        self,
        pool: asyncpg.Pool,
        user_service: UserService | None = None,
    ) -> None:
        self._pool = pool
        self._user_service = user_service or UserService(pool)

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_membership(row: asyncpg.Record) -> TenantMembership:
        """Convert an asyncpg Record to a TenantMembership dataclass."""
        return TenantMembership(
            user_id=str(row["user_id"]),
            tenant_id=str(row["tenant_id"]),
            role=cast("Literal['owner', 'member']", row["role"]),
            joined_at=row.get("joined_at"),
        )

    # ── authorization checks ─────────────────────────────────────────────────

    async def _require_owner(self, tenant_id: str, user_id: str) -> None:
        """Raise PermissionError if *user_id* is not an owner of *tenant_id*."""
        role = await self.get_user_role(tenant_id, user_id)
        if role != "owner":
            raise PermissionError(f"Only owners can add members to tenant {tenant_id!r}")

    async def _require_member(self, tenant_id: str, user_id: str) -> None:
        """Raise PermissionError if *user_id* is not a member of *tenant_id*."""
        role = await self.get_user_role(tenant_id, user_id)
        if role is None:
            raise PermissionError(f"User {user_id!r} is not a member of tenant {tenant_id!r}")

    async def _require_owner_or_self(
        self,
        tenant_id: str,
        actor_id: str,
        target_id: str,
        action: str,
    ) -> None:
        """Raise PermissionError unless *actor_id* is an owner or removing themselves.

        *action* is used in the error message (e.g. ``"remove members"``).
        """
        role = await self.get_user_role(tenant_id, actor_id)
        if role != "owner" and actor_id != target_id:
            raise PermissionError(f"Only owners can {action} in tenant {tenant_id!r}")

    # ── public API ───────────────────────────────────────────────────────────

    async def add_member(
        self,
        tenant_id: str,
        user_email: str,
        added_by_user_id: str,
        role: str = "member",
    ) -> TenantMembership:
        """Add a user to a tenant.

        Args:
            tenant_id: Target tenant.
            user_email: Email of the user to add.
            added_by_user_id: UUID of the user performing the action (must be owner).
            role: Role to assign — ``"owner"`` or ``"member"`` (default).

        Returns:
            The created (or existing) ``TenantMembership``.

        Raises:
            PermissionError: If ``added_by_user_id`` is not an owner.
            ValueError: If ``user_email`` does not match any user.
        """
        await self._require_owner(tenant_id, added_by_user_id)

        target_user = await self._user_service.get_user_by_email(user_email)
        if target_user is None:
            raise ValueError(f"User with email {user_email!r} not found")

        row = await self._pool.fetchrow(
            "INSERT INTO rag_user_tenant_memberships (user_id, tenant_id, role) "
            "VALUES ($1::uuid, $2, $3) "
            "ON CONFLICT (user_id, tenant_id) DO NOTHING "
            "RETURNING user_id, tenant_id, role, joined_at",
            target_user.id,
            tenant_id,
            role,
        )

        if row is None:
            # Conflict — fetch the existing row.
            row = await self._pool.fetchrow(
                "SELECT user_id, tenant_id, role, joined_at "
                "FROM rag_user_tenant_memberships "
                "WHERE user_id = $1::uuid AND tenant_id = $2",
                target_user.id,
                tenant_id,
            )
            if row is None:
                raise RuntimeError(
                    f"Membership row not found after conflict for "
                    f"user={target_user.id!r} tenant={tenant_id!r}"
                )

        logger.info(
            "Added user %s (%s) to tenant %s as %s",
            target_user.id[:8],
            user_email,
            tenant_id,
            row["role"],
        )
        return self._row_to_membership(row)

    async def remove_member(
        self,
        tenant_id: str,
        user_id: str,
        removed_by_user_id: str,
    ) -> None:
        """Remove a user from a tenant.

        Args:
            tenant_id: Target tenant.
            user_id: UUID of the user to remove.
            removed_by_user_id: UUID of the user performing the action.

        Raises:
            PermissionError: If ``removed_by_user_id`` is neither an owner nor the
                same user.
            ValueError: If removing the last owner of the tenant.
        """
        async with self._pool.acquire() as conn:
            transaction = conn.transaction()
            if isawaitable(transaction):
                transaction = await transaction
            async with transaction:
                # Owner check — runs inside the transaction alongside the DELETE
                # to prevent TOCTOU race between the auth check and removal.
                actor_row = await conn.fetchrow(
                    "SELECT role FROM rag_user_tenant_memberships "
                    "WHERE user_id = $1::uuid AND tenant_id = $2",
                    removed_by_user_id,
                    tenant_id,
                )
                role = actor_row["role"] if actor_row is not None else None
                if role != "owner" and removed_by_user_id != user_id:
                    raise PermissionError(f"Only owners can remove members in tenant {tenant_id!r}")

                target_row = actor_row
                if removed_by_user_id != user_id:
                    target_row = await conn.fetchrow(
                        "SELECT role FROM rag_user_tenant_memberships "
                        "WHERE user_id = $1::uuid AND tenant_id = $2",
                        user_id,
                        tenant_id,
                    )
                target_role = target_row["role"] if target_row is not None else None

                if target_role == "owner":
                    owner_count = await conn.fetchval(
                        "SELECT COUNT(*) FROM rag_user_tenant_memberships "
                        "WHERE tenant_id = $1 AND role = 'owner'",
                        tenant_id,
                    )
                    if owner_count is not None and owner_count <= 1:
                        raise ValueError(f"Cannot remove the last owner of tenant {tenant_id!r}")

                await conn.execute(
                    "DELETE FROM rag_user_tenant_memberships "
                    "WHERE user_id = $1::uuid AND tenant_id = $2",
                    user_id,
                    tenant_id,
                )

        logger.info("Removed user %s from tenant %s", user_id[:8], tenant_id)

    async def list_members(
        self,
        tenant_id: str,
        requesting_user_id: str,
    ) -> list[tuple[User, str]]:
        """List all members of a tenant with their roles.

        Args:
            tenant_id: Target tenant.
            requesting_user_id: UUID of the user making the request.

        Returns:
            List of ``(User, role)`` tuples, one per member.

        Raises:
            PermissionError: If ``requesting_user_id`` is not a member.
        """
        await self._require_member(tenant_id, requesting_user_id)

        rows = await self._pool.fetch(
            "SELECT user_id, role "
            "FROM rag_user_tenant_memberships "
            "WHERE tenant_id = $1 "
            "ORDER BY joined_at",
            tenant_id,
        )

        result: list[tuple[User, str]] = []
        for row in rows:
            uid = str(row["user_id"])
            role = cast(str, row["role"])
            user = await self._user_service.get_user_by_id(uid)
            if user is not None:
                result.append((user, role))

        return result

    async def get_user_role(self, tenant_id: str, user_id: str) -> str | None:
        """Return the role of a user in a tenant, or ``None`` if not a member.

        Args:
            tenant_id: Target tenant.
            user_id: UUID of the user.

        Returns:
            ``"owner"``, ``"member"``, or ``None``.
        """
        row = await self._pool.fetchrow(
            "SELECT role FROM rag_user_tenant_memberships "
            "WHERE user_id = $1::uuid AND tenant_id = $2",
            user_id,
            tenant_id,
        )
        if row is None:
            return None
        return cast(str, row["role"])

    async def is_member(self, tenant_id: str, user_id: str) -> bool:
        """Return ``True`` if *user_id* is a member of *tenant_id*."""
        return await self.get_user_role(tenant_id, user_id) is not None

    async def is_owner(self, tenant_id: str, user_id: str) -> bool:
        """Return ``True`` if *user_id* is an owner of *tenant_id*."""
        return await self.get_user_role(tenant_id, user_id) == "owner"

    async def count_members(self, tenant_id: str) -> int:
        """Return the total number of members in *tenant_id*."""
        count = await self._pool.fetchval(
            "SELECT COUNT(*) FROM rag_user_tenant_memberships WHERE tenant_id = $1",
            tenant_id,
        )
        return count if count is not None else 0
