"""
Password hashing with bcrypt.

Uses bcrypt only (not hashlib) for password storage.
"""

from __future__ import annotations

import bcrypt

PASSWORD_MIN_LENGTH: int = 8
"""Minimum allowed password length."""


def hash_password(password: str) -> str:
    """Hash a password with bcrypt (12 rounds).

    Args:
        password: The plaintext password to hash.

    Returns:
        A bcrypt hash string starting with ``$2b$12$``.
    """
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()


def verify_password(password: str, hashed: str) -> bool:
    """Verify a password against a bcrypt hash.

    Args:
        password: The plaintext password to check.
        hashed: The bcrypt hash string to compare against.

    Returns:
        True when the password matches the hash.
    """
    return bcrypt.checkpw(password.encode(), hashed.encode())


def validate_password_strength(password: str) -> list[str]:
    """Validate password strength and return a list of issues.

    An empty list means the password is valid.

    Args:
        password: The plaintext password to validate.

    Returns:
        A list of human-readable issue descriptions.
    """
    issues: list[str] = []

    if not password:
        issues.append("Password cannot be empty.")
        return issues

    if len(password) < PASSWORD_MIN_LENGTH:
        issues.append(
            f"Password must be at least {PASSWORD_MIN_LENGTH} characters in length."
        )

    return issues


def create_test_password() -> str:
    """Return a stable test password for test fixtures.

    Returns:
        ``"test-password-123"``
    """
    return "test-password-123"
