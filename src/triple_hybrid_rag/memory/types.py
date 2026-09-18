"""Shared memory contracts for the package and optional provider adapters."""

from dataclasses import dataclass
from enum import Enum


class MemoryStoreError(ValueError):
    """Raised when a memory store cannot satisfy a scoped request safely."""


class MemoryOwnershipConflictError(MemoryStoreError):
    """Raised when a public memory_id already belongs to another subject."""


class MemoryResolutionPolicy(str, Enum):
    """Conflict visibility policies for memory retrieval."""

    TRUSTED_ONLY = "trusted_only"
    INCLUDE_CONFLICTS = "include_conflicts"


@dataclass(frozen=True)
class MemoryProviderHealth:
    """Sanitized readiness summary for an external memory provider."""

    provider_name: str
    ready: bool
    status: str
    conditions: dict[str, bool]
    message: str = ""
