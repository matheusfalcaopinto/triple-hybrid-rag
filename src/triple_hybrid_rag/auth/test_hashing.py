"""
TDD tests for password hashing module.

RED phase: these tests define the expected contract before implementation.
"""

from __future__ import annotations

from triple_hybrid_rag.auth.hashing import (
    PASSWORD_MIN_LENGTH,
    create_test_password,
    hash_password,
    validate_password_strength,
    verify_password,
)


def test_hash_and_verify_roundtrip() -> None:
    """Hashing a password then verifying with the same password succeeds."""
    password = create_test_password()
    hashed = hash_password(password)
    assert verify_password(password, hashed) is True


def test_hash_is_deterministically_different() -> None:
    """Two hashes of the same password are different (salt ensures uniqueness)."""
    password = create_test_password()
    hash_a = hash_password(password)
    hash_b = hash_password(password)
    assert hash_a != hash_b


def test_verify_wrong_password_fails() -> None:
    """Verifying with a different password returns False."""
    hashed = hash_password(create_test_password())
    assert verify_password("some-other-password-456", hashed) is False


def test_short_password_rejected() -> None:
    """A password shorter than PASSWORD_MIN_LENGTH returns an issue list."""
    issues = validate_password_strength("a" * (PASSWORD_MIN_LENGTH - 1))
    assert isinstance(issues, list)
    assert len(issues) > 0
    assert any("length" in issue.lower() for issue in issues)


def test_empty_password_rejected() -> None:
    """An empty string fails validation with at least one issue."""
    issues = validate_password_strength("")
    assert isinstance(issues, list)
    assert len(issues) > 0


def test_hash_output_is_string() -> None:
    """hash_password returns a str that starts with the bcrypt $2b$12$ prefix."""
    hashed = hash_password(create_test_password())
    assert isinstance(hashed, str)
    assert hashed.startswith("$2b$12$")
