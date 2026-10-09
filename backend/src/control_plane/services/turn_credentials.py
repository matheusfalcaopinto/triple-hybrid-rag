"""Short-lived Coturn REST credentials for browser WebRTC peers."""

from __future__ import annotations

import base64
import hashlib
import hmac
from datetime import UTC, datetime

from control_plane.config import Settings, settings


def build_turn_credentials(
    *,
    scope: str,
    subject_id: str,
    active_settings: Settings = settings,
    now: datetime | None = None,
) -> dict[str, object] | None:
    """Return browser-safe ICE credentials without exposing the shared secret."""
    urls = active_settings.configured_turn_urls
    secret_value: object = active_settings.turn_shared_secret
    secret = (
        secret_value.get_secret_value()
        if hasattr(secret_value, "get_secret_value")
        else str(secret_value or "")
    )
    if not urls or not secret:
        return None

    ttl_seconds = int(active_settings.turn_credential_ttl_seconds)
    issued_at = now or datetime.now(UTC)
    expires_at = int(issued_at.timestamp()) + ttl_seconds
    normalized_scope = "".join(
        character if character.isalnum() or character in "_.:-" else "-"
        for character in scope.strip()
    ) or "webrtc"
    username = f"{expires_at}:{normalized_scope}:{subject_id}"
    digest = hmac.new(secret.encode("utf-8"), username.encode("utf-8"), hashlib.sha1).digest()
    credential = base64.b64encode(digest).decode("ascii")
    return {
        "urls": urls,
        "username": username,
        "credential": credential,
        "ttl_seconds": ttl_seconds,
    }
