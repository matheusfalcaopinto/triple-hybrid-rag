"""Call validation fixtures for the v4 voice-agent suite."""

from .manifest import CAPABILITIES, CASES, GATES, MANIFEST_VERSION, SUITE_MANIFEST, suite_manifest
from .scope import CallTestScope
from .store import (
    ARM_TTL_SECONDS,
    MAX_CALL_ATTEMPTS,
    RESERVATION_TTL_SECONDS,
    FixtureUncertainError,
    ReservationError,
    ScopeError,
    SuiteStore,
    SuiteStoreError,
    UnsupportedFixtureError,
    controlled_wait_seconds,
    normalize_phone,
    redact_phone,
    stable_phone_hash,
)

__all__ = [
    "ARM_TTL_SECONDS",
    "CAPABILITIES",
    "CASES",
    "GATES",
    "MANIFEST_VERSION",
    "MAX_CALL_ATTEMPTS",
    "RESERVATION_TTL_SECONDS",
    "SUITE_MANIFEST",
    "CallTestScope",
    "FixtureUncertainError",
    "ReservationError",
    "ScopeError",
    "SuiteStore",
    "SuiteStoreError",
    "UnsupportedFixtureError",
    "controlled_wait_seconds",
    "normalize_phone",
    "redact_phone",
    "stable_phone_hash",
    "suite_manifest",
]

