"""Security helpers for legacy runtime control and Twilio callback routes."""

from __future__ import annotations

import secrets
from collections.abc import Mapping
from typing import Any

from fastapi import HTTPException, Request, status
from starlette.datastructures import FormData
from twilio.request_validator import RequestValidator

from .config import SETTINGS

_DEV_ENVS = {"dev", "development", "test", "testing", "local"}


def require_service_bearer(request: Request) -> None:
    """Require the configured service bearer token for internal runtime APIs."""
    expected = SETTINGS.service_api_bearer_token
    supplied = _authorization_bearer(request.headers.get("authorization", ""))
    if not expected or not supplied or not secrets.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def validate_twilio_callback(request: Request, form: FormData) -> None:
    """Validate Twilio signature for a callback request, failing closed by default."""
    if not SETTINGS.twilio_validate_signature:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="twilio signature validation is required",
        )
    if SETTINGS.twilio_signature_bypass and SETTINGS.app_env.lower() in _DEV_ENVS:
        return
    if not SETTINGS.twilio_auth_token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="twilio auth token is not configured",
        )

    signature = request.headers.get("X-Twilio-Signature", "")
    url = canonical_callback_url(request)
    params = _form_params(form)
    validator = RequestValidator(SETTINGS.twilio_auth_token)
    if not signature or not validator.validate(url, params, signature):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="invalid twilio signature",
        )


def canonical_callback_url(request: Request) -> str:
    """Reconstruct the externally signed callback URL."""
    if SETTINGS.app_public_domain:
        scheme = SETTINGS.app_scheme_override or "https"
        base = f"{scheme}://{SETTINGS.app_public_domain}{request.url.path}"
        return f"{base}?{request.url.query}" if request.url.query else base
    return str(request.url)


def redact_phone(value: Any) -> str:
    """Return a log-safe representation of an E.164-like phone number."""
    text = str(value or "")
    if len(text) <= 6:
        return "***" if text else ""
    return f"{text[:3]}***{text[-3:]}"


def _authorization_bearer(header: str) -> str:
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return token.strip()


def _form_params(form: FormData) -> Mapping[str, str]:
    return {str(key): str(value) for key, value in form.multi_items()}
