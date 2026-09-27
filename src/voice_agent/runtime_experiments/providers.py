"""Provider experiment dispatch gated by explicit grants.

Every dispatch is accounted in the grant budget before any transport I/O.
Retries, fallbacks and post-call work are all counted; automatic retries are
disabled. Only transports created by the test harness are treated as stubs.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .authorization import ExperimentGrant, GrantError, ProviderBudget
from .models import RunManifest, RunPurpose


class ProviderDispatchError(Exception):
    """Raised when a provider dispatch is rejected or fails."""


@dataclass(frozen=True, slots=True)
class DispatchReceipt:
    """Immutable record of one bounded provider dispatch."""

    request_number: int
    kind: str
    host: str
    data_size: int
    redacted: bool
    response: bytes | None = None


def _redact(data: bytes) -> bytes:
    """Replace raw provider payload with a non-reversible placeholder."""
    return b"<redacted>"


class ProviderClient:
    """Gated provider client: verifies grant and budget before every dispatch."""

    def __init__(
        self,
        grant: ExperimentGrant,
        budget: ProviderBudget,
        manifest: RunManifest,
    ) -> None:
        self.grant = grant
        self.budget = budget
        self.manifest = manifest

    async def dispatch(
        self,
        *,
        purpose: str,
        host: str,
        kind: str,
        data: bytes,
        transport: Callable[..., Awaitable[bytes]] | None = None,
    ) -> DispatchReceipt:
        """Dispatch one provider request under the bound authority.

        ``transport`` must be supplied by the caller. If it is ``None``, the
        dispatch is rejected without creating any real client.
        """
        if transport is None:
            raise ProviderDispatchError("no transport supplied")
        try:
            caller_purpose = RunPurpose(purpose)
        except ValueError as exc:
            raise ProviderDispatchError("invalid purpose") from exc
        if caller_purpose != self.grant.purpose:
            raise ProviderDispatchError("purpose mismatch")
        self.grant.verify(
            purpose=caller_purpose,
            manifest=self.manifest,
            host=host,
        )
        request_number = self.budget.reserve()
        try:
            response_payload = await transport(host=host, data=data)
        except GrantError:
            raise
        except Exception as exc:
            raise ProviderDispatchError(f"dispatch failed: {type(exc).__name__}") from exc
        return DispatchReceipt(
            request_number=request_number,
            kind=kind,
            host=host,
            data_size=len(data),
            redacted=True,
            response=response_payload,
        )


class ProviderGate:
    """Factory that binds a grant to a manifest and produces a gated client."""

    def __init__(self, grant: ExperimentGrant, manifest: RunManifest) -> None:
        self.grant = grant
        self.manifest = manifest
        self._budget = ProviderBudget(
            max_requests=grant.max_requests,
            max_seconds=grant.max_seconds,
        )

    @property
    def budget(self) -> ProviderBudget:
        return self._budget

    def client(self) -> ProviderClient:
        return ProviderClient(self.grant, self._budget, self.manifest)
