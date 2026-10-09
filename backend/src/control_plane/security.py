"""Security helpers for provider callbacks accepted by the control-plane."""

from __future__ import annotations

from collections.abc import Mapping

from fastapi import HTTPException, Request, status
from starlette.datastructures import FormData
from twilio.request_validator import RequestValidator

from control_plane.config import settings

_DEVELOPMENT_ENVS = {"development"}


def require_legacy_twilio_webhook() -> None:
    """Keep the control-plane provider callbacks quarantined behind an explicit flag."""
    if not settings.legacy_twilio_webhooks_enabled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="legacy control-plane Twilio webhook is disabled",
        )


def validate_twilio_callback(request: Request, form: FormData) -> None:
    """Validate a Twilio form callback before any lookup or mutation."""
    if not settings.twilio_validate_signature:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="twilio signature validation is required",
        )
    if settings.twilio_signature_bypass and settings.app_env in _DEVELOPMENT_ENVS:
        return
    if settings.twilio_auth_token is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="twilio auth token is not configured",
        )

    signature = request.headers.get("X-Twilio-Signature", "")
    token = settings.twilio_auth_token.get_secret_value()
    validator = RequestValidator(token)
    if not signature or not validator.validate(
        _canonical_callback_url(request),
        _form_params(form),
        signature,
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="invalid twilio signature",
        )


def _canonical_callback_url(request: Request) -> str:
    """Return the public URL Twilio used when computing the signature."""
    if settings.control_plane_public_base_url:
        base = settings.control_plane_public_base_url.rstrip("/")
        url = f"{base}{request.url.path}"
        return f"{url}?{request.url.query}" if request.url.query else url
    return str(request.url)


def _form_params(form: FormData) -> Mapping[str, str]:
    return {str(key): str(value) for key, value in form.multi_items()}
