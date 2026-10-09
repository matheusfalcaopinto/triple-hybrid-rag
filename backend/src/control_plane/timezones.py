"""Validation for configured operational timezones; never infer a person's location."""

from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def validate_service_timezone(value: str) -> str:
    """Keep an explicit IANA key unchanged, including UTC, or reject it."""
    try:
        ZoneInfo(value)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError("timezone must be a valid IANA timezone key") from exc
    return value
