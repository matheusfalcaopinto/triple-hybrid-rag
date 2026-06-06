"""
Provider secret encryption helpers.

Uses Fernet authenticated encryption for write-only provider profile secrets.
"""

# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownVariableType=false

from __future__ import annotations

from cryptography.fernet import Fernet, InvalidToken

from triple_hybrid_rag.config import RAGConfig, get_settings


class ProviderSecretUnavailableError(RuntimeError):
    """Raised when provider secret encryption cannot safely proceed."""


def secret_key_available(config: RAGConfig | None = None) -> bool:
    """Return whether a usable provider secret key is configured.

    Args:
        config: Optional settings object. Defaults to the process settings.

    Returns:
        True when the configured provider secret key can initialize Fernet.
    """

    try:
        _fernet(config)
    except ProviderSecretUnavailableError:
        return False
    return True


def encrypt_secret(plaintext: str, config: RAGConfig | None = None) -> str:
    """Encrypt a provider secret with the configured Fernet key.

    Args:
        plaintext: Secret value to encrypt.
        config: Optional settings object. Defaults to the process settings.

    Returns:
        URL-safe base64 Fernet token as ASCII text.

    Raises:
        ProviderSecretUnavailableError: If the provider secret key is missing or malformed.
    """

    token = _fernet(config).encrypt(plaintext.encode("utf-8"))
    return token.decode("ascii")


def decrypt_secret(ciphertext: str, config: RAGConfig | None = None) -> str:
    """Decrypt a provider secret with the configured Fernet key.

    Args:
        ciphertext: Fernet token to decrypt.
        config: Optional settings object. Defaults to the process settings.

    Returns:
        Decrypted secret value.

    Raises:
        ProviderSecretUnavailableError: If the key is unavailable or the token is invalid.
    """

    try:
        plaintext = _fernet(config).decrypt(ciphertext.encode("ascii"))
    except (InvalidToken, UnicodeEncodeError) as exc:
        raise ProviderSecretUnavailableError("Provider secret could not be decrypted") from exc
    return plaintext.decode("utf-8")


def _fernet(config: RAGConfig | None = None) -> Fernet:
    settings = config or get_settings()
    key = settings.provider_secret_key
    if not key:
        raise ProviderSecretUnavailableError("Provider secret key is not configured")
    key = key.strip()
    if not key:
        raise ProviderSecretUnavailableError("Provider secret key is not configured")
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise ProviderSecretUnavailableError("Provider secret key is not usable") from exc
