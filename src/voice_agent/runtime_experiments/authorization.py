"""Bounded opt-in authority for provider-facing runtime experiments.

Grants are explicit, time-bound and hash-bound. No grant is ever auto-approved,
and test fixtures are never treated as authorization for a real experiment.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from .models import RunManifest, RunPurpose


class GrantError(Exception):
    """Raised when a grant is missing, expired, mismatched or exhausted."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


GrantPurpose = Literal["offline", "assets", "tts", "benchmark", "tool-smoke"]


@dataclass(frozen=True, slots=True)
class ExperimentGrant:
    """Immutable authorization for a specific provider experiment."""

    grant_id: str
    purpose: RunPurpose
    created_at: datetime
    expires_at: datetime
    reference_sha256: str
    source_sha256: str
    baseline_profile_sha256: str
    candidate_profile_sha256: str
    corpus_sha256: str
    voice_sha256: str
    llm_model: str
    stt_model: str
    tts_model: str
    hosts: frozenset[str]
    max_requests: int
    max_seconds: float

    def _check_hashes(self, manifest: RunManifest) -> None:
        if self.reference_sha256 != manifest.reference_sha256:
            raise GrantError("reference hash mismatch")
        if self.source_sha256 != manifest.source_sha256:
            raise GrantError("source hash mismatch")
        if self.baseline_profile_sha256 != manifest.baseline_profile_sha256:
            raise GrantError("baseline profile hash mismatch")
        if self.candidate_profile_sha256 != manifest.candidate_profile_sha256:
            raise GrantError("candidate profile hash mismatch")
        if self.corpus_sha256 != manifest.corpus_sha256:
            raise GrantError("corpus hash mismatch")

    def verify(
        self,
        *,
        purpose: RunPurpose,
        manifest: RunManifest,
        host: str | None = None,
    ) -> None:
        """Validate every declared boundary before any client is created."""
        now = datetime.now(timezone.utc)
        if now < self.created_at or now >= self.expires_at:
            raise GrantError("grant expired or not yet valid")
        if purpose != self.purpose:
            raise GrantError("purpose mismatch")
        if manifest.purpose != self.purpose:
            raise GrantError("grant purpose does not match run manifest purpose")
        self._check_hashes(manifest)
        if manifest.voice_sha256 != self.voice_sha256:
            raise GrantError("voice hash mismatch")
        if manifest.llm_model != self.llm_model:
            raise GrantError("llm model mismatch")
        if manifest.stt_model != self.stt_model:
            raise GrantError("stt model mismatch")
        if manifest.tts_model != self.tts_model:
            raise GrantError("tts model mismatch")
        if host is not None and host not in self.hosts:
            raise GrantError(f"host not approved: {host}")


@dataclass
class ProviderBudget:
    """Pre-paid, bounded budget: every dispatch is accounted before I/O."""

    max_requests: int
    max_seconds: float
    started_at: float = field(default_factory=time.monotonic)
    reserved: int = 0

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def remaining_requests(self) -> int:
        return max(0, self.max_requests - self.reserved)

    def reserve(self) -> int:
        """Return the next request number or raise GrantError if budget is exhausted."""
        if self.reserved >= self.max_requests:
            raise GrantError("request budget exhausted")
        if self.elapsed_seconds >= self.max_seconds:
            raise GrantError("time budget exhausted")
        self.reserved += 1
        return self.reserved

    def snapshot(self) -> dict[str, object]:
        return {
            "max_requests": self.max_requests,
            "reserved_requests": self.reserved,
            "max_seconds": self.max_seconds,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "remaining_requests": self.remaining_requests,
        }
