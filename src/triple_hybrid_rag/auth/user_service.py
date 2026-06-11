"""
UserService — CRUD operations for the rag_users table.

Follows the same asyncpg.Pool-based service pattern as TenantService.
Password hashing and validation are delegated to ``auth.hashing``.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import asyncpg

from triple_hybrid_rag.auth.hashing import (
    hash_password,
    validate_password_strength,
)
from triple_hybrid_rag.auth.models import User

logger = logging.getLogger(__name__)

_SELECT_COLUMNS = (
    "id, email, password_hash, display_name, is_admin, "
    "password_changed_at, created_at, updated_at"
)


class UserService:
    """CRUD operations for user accounts.

    Args:
        pool: asyncpg connection pool.
    """

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_user(row: asyncpg.Record) -> User:
        """Convert an asyncpg Record to a User dataclass."""
        return User(
            id=str(row["id"]),
            email=row["email"],
            password_hash=row["password_hash"],
            display_name=row["display_name"],
            is_admin=row["is_admin"],
            password_changed_at=row["password_changed_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ── create ───────────────────────────────────────────────────────────────

    async def create_user(
        self,
        email: str,
        password: str,
        display_name: str | None = None,
        is_admin: bool = False,
    ) -> User:
        """Create a new user account.

        Args:
            email: Unique email address.
            password: Plaintext password (validated for strength, then bcrypt-hashed).
            display_name: Optional human-readable name.
            is_admin: Whether the user is an administrator.

        Returns:
            The newly created User.

        Raises:
            ValueError: If the password is too weak or the email already exists.
        """
        # Validate password strength.
        issues = validate_password_strength(password)
        if issues:
            raise ValueError("; ".join(issues))

        password_hash = hash_password(password)

        try:
            row = await self._pool.fetchrow(
                f"INSERT INTO rag_users (email, password_hash, display_name, is_admin) "
                f"VALUES ($1, $2, $3, $4) "
                f"RETURNING {_SELECT_COLUMNS}",
                email,
                password_hash,
                display_name,
                is_admin,
            )
        except asyncpg.UniqueViolationError:
            raise ValueError(f"User with email '{email}' already exists") from None

        logger.info("Created user %s (%s)", row["id"], email)
        return self._row_to_user(row)

    # ── read ─────────────────────────────────────────────────────────────────

    async def get_user_by_email(self, email: str) -> User | None:
        """Look up a user by email address.

        Args:
            email: The email to search for.

        Returns:
            User or None if not found.
        """
        row = await self._pool.fetchrow(
            f"SELECT {_SELECT_COLUMNS} FROM rag_users WHERE email = $1",
            email,
        )
        if row is None:
            return None
        return self._row_to_user(row)

    async def get_user_by_id(self, user_id: str) -> User | None:
        """Look up a user by primary key.

        Args:
            user_id: The UUID of the user.

        Returns:
            User or None if not found.
        """
        row = await self._pool.fetchrow(
            f"SELECT {_SELECT_COLUMNS} FROM rag_users WHERE id = $1",
            user_id,
        )
        if row is None:
            return None
        return self._row_to_user(row)

    async def list_users(self) -> list[User]:
        """Return all users ordered by email.

        Returns:
            List of User dataclasses.
        """
        rows = await self._pool.fetch(
            f"SELECT {_SELECT_COLUMNS} FROM rag_users ORDER BY email"
        )
        return [self._row_to_user(r) for r in rows]

    # ── admin promotion / demotion ───────────────────────────────────────────

    async def promote_to_admin(self, user_id: str) -> User:
        """Promote a user to administrator.

        Args:
            user_id: The UUID of the user to promote.

        Returns:
            The updated User with ``is_admin=True``.

        Raises:
            ValueError: If the user does not exist.
        """
        row = await self._pool.fetchrow(
            f"UPDATE rag_users SET is_admin = TRUE WHERE id = $1 "
            f"RETURNING {_SELECT_COLUMNS}",
            user_id,
        )
        if row is None:
            raise ValueError(f"User {user_id} not found")
        logger.info("Promoted user %s to admin", user_id)
        return self._row_to_user(row)

    async def demote_from_admin(self, user_id: str) -> User:
        """Demote a user from administrator.

        Guards against removing the last admin.

        Args:
            user_id: The UUID of the user to demote.

        Returns:
            The updated User with ``is_admin=False``.

        Raises:
            ValueError: If the user is the last remaining admin, is not an
                admin, or does not exist.
        """
        admin_count = await self.count_admins()
        if admin_count <= 1:
            raise ValueError(
                "Cannot demote the last admin user. "
                "Promote another user to admin first."
            )

        row = await self._pool.fetchrow(
            f"UPDATE rag_users SET is_admin = FALSE "
            f"WHERE id = $1 AND is_admin = TRUE "
            f"RETURNING {_SELECT_COLUMNS}",
            user_id,
        )
        if row is None:
            raise ValueError("User is not an admin or does not exist")
        logger.info("Demoted user %s from admin", user_id)
        return self._row_to_user(row)

    # ── password change ──────────────────────────────────────────────────────

    async def change_password(self, user_id: str, new_password: str) -> None:
        """Update a user's password hash and reset the password-changed timestamp.

        Args:
            user_id: The UUID of the user.
            new_password: The new plaintext password.

        Raises:
            ValueError: If the new password is too weak.
        """
        issues = validate_password_strength(new_password)
        if issues:
            raise ValueError("; ".join(issues))

        password_hash = hash_password(new_password)
        await self._pool.execute(
            "UPDATE rag_users SET password_hash = $1, password_changed_at = $2 "
            "WHERE id = $3",
            password_hash,
            datetime.now(UTC),
            user_id,
        )
        logger.info("Changed password for user %s", user_id)

    # ── delete ───────────────────────────────────────────────────────────────

    async def delete_user(self, user_id: str) -> None:
        """Delete a user by ID. Memberships cascade via foreign key.

        Args:
            user_id: The UUID of the user to delete.
        """
        await self._pool.execute(
            "DELETE FROM rag_users WHERE id = $1",
            user_id,
        )
        logger.info("Deleted user %s", user_id)

    # ── utilities ────────────────────────────────────────────────────────────

    async def count_admins(self) -> int:
        """Return the number of users with ``is_admin = TRUE``.

        Returns:
            Admin count as an integer.
        """
        result = await self._pool.fetchval(
            "SELECT COUNT(*) FROM rag_users WHERE is_admin = TRUE"
        )
        return int(result)
