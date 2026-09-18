"""Safe model variant swapping primitives.

Model variant swapping is disabled by default and never performs live downloads
unless a caller provides an explicit backend implementation. The default manager
models the lifecycle deterministically for CLI status and unit tests.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)


class ModelSwapError(RuntimeError):
    """Base exception for model swapping failures."""


class ModelSwapDisabledError(ModelSwapError):
    """Raised when a mutating model swap operation is attempted while disabled."""


class ModelPreflightError(ModelSwapError):
    """Raised when a target model cannot pass preflight checks."""


class ModelDownloadBackend(Protocol):
    """Synchronous backend seam for tests or operator-provided download services."""

    def available_models(self) -> Iterable[str]: ...

    def is_downloaded(self, model_id: str) -> bool: ...

    def download_model(self, model_id: str) -> None: ...


@dataclass(frozen=True)
class ModelPreflightResult:
    """Deterministic preflight result for one model variant."""

    model_id: str
    enabled: bool
    allowed: bool
    downloaded: bool
    available: bool
    reason: str

    @property
    def ok(self) -> bool:
        """Return whether the model is selectable by the current manager."""

        return self.enabled and self.allowed and self.available

    def to_dict(self) -> dict[str, str | bool]:
        """Return JSON-compatible status metadata."""

        return {
            "model_id": self.model_id,
            "enabled": self.enabled,
            "allowed": self.allowed,
            "downloaded": self.downloaded,
            "available": self.available,
            "ok": self.ok,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ModelSwapResult:
    """Result of a model lifecycle transition."""

    active_model: str
    previous_model: str | None
    target_model: str | None
    drained_requests: int
    status: str

    def to_dict(self) -> dict[str, str | int | None]:
        """Return JSON-compatible transition metadata."""

        return {
            "active_model": self.active_model,
            "previous_model": self.previous_model,
            "target_model": self.target_model,
            "drained_requests": self.drained_requests,
            "status": self.status,
        }


@dataclass
class ModelSwapState:
    """In-memory model variant state used by the default manager."""

    active_model: str
    previous_model: str | None = None
    downloaded_models: set[str] = field(default_factory=set)
    active_requests: int = 0
    drained_requests: int = 0


class ModelSwapManager:
    """Coordinate explicit, zero-downtime model variant swaps.

    Args:
        config: Optional settings object. Defaults to process settings.
        backend: Optional synchronous backend for preflight/download state.
        active_model: Optional initial active model override for tests.
        drain_poll_seconds: Poll interval while waiting for active requests.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        backend: ModelDownloadBackend | None = None,
        active_model: str | None = None,
        drain_poll_seconds: float = 0.01,
    ) -> None:
        self.config: RAGConfig = config or get_settings()
        self.backend: ModelDownloadBackend | None = backend
        initial_model = (
            active_model or self.config.rag_active_model_variant or self.config.openai_model
        )
        self.state: ModelSwapState = ModelSwapState(
            active_model=initial_model,
            downloaded_models={initial_model},
        )
        self.drain_poll_seconds: float = drain_poll_seconds

    def preflight_check(self, model_id: str) -> ModelPreflightResult:
        """Check whether a model variant is allowed and available."""

        normalized_model = self._normalize_model_id(model_id)
        allowed_models = self._allowed_models()
        backend_models: set[str] = (
            set(self.backend.available_models()) if self.backend is not None else set()
        )
        allowed = not allowed_models or normalized_model in allowed_models
        available = normalized_model in allowed_models or normalized_model in backend_models
        downloaded = normalized_model in self.state.downloaded_models or (
            self.backend is not None and self.backend.is_downloaded(normalized_model)
        )
        enabled = bool(self.config.rag_model_swap_enabled)

        if not enabled:
            reason = "model swapping is disabled"
        elif not allowed:
            reason = "model is not in the allowed variant list"
        elif not available:
            reason = "model is not available from configured variants or backend"
        elif downloaded:
            reason = "model is ready"
        else:
            reason = "model is available but not downloaded"

        return ModelPreflightResult(
            model_id=normalized_model,
            enabled=enabled,
            allowed=allowed,
            downloaded=downloaded,
            available=available,
            reason=reason,
        )

    def download_model(self, model_id: str) -> ModelPreflightResult:
        """Download or mark a model as prepared after explicit admin intent."""

        self._require_enabled()
        preflight = self.preflight_check(model_id)
        if not preflight.allowed or not preflight.available:
            raise ModelPreflightError(preflight.reason)
        if self.backend is not None and not preflight.downloaded:
            self.backend.download_model(preflight.model_id)
        self.state.downloaded_models.add(preflight.model_id)
        logger.info("Model variant %s prepared for swapping", preflight.model_id)
        return self.preflight_check(preflight.model_id)

    def swap_model(self, from_model: str, to_model: str) -> ModelSwapResult:
        """Drain in-flight requests, then switch the active model variant."""

        self._require_enabled()
        expected_current = self._normalize_model_id(from_model)
        target_model = self._normalize_model_id(to_model)
        if expected_current != self.state.active_model:
            raise ModelPreflightError(
                f"active model is {self.state.active_model}, not requested source {expected_current}"
            )
        preflight = self.preflight_check(target_model)
        if not preflight.allowed or not preflight.available:
            raise ModelPreflightError(preflight.reason)

        drained = self.drain_requests()
        self.state.previous_model = self.state.active_model
        self.state.active_model = target_model
        self.state.downloaded_models.add(target_model)
        logger.info("Swapped model variant from %s to %s", expected_current, target_model)
        return ModelSwapResult(
            active_model=self.state.active_model,
            previous_model=self.state.previous_model,
            target_model=target_model,
            drained_requests=drained,
            status="swapped",
        )

    def rollback_model(self) -> ModelSwapResult:
        """Roll back to the previous active model after draining requests."""

        self._require_enabled()
        if self.state.previous_model is None:
            raise ModelPreflightError("no previous model is available for rollback")
        drained = self.drain_requests()
        target_model = self.state.previous_model
        old_active = self.state.active_model
        self.state.active_model = target_model
        self.state.previous_model = old_active
        logger.info("Rolled back active model variant to %s", target_model)
        return ModelSwapResult(
            active_model=self.state.active_model,
            previous_model=self.state.previous_model,
            target_model=target_model,
            drained_requests=drained,
            status="rolled_back",
        )

    def drain_requests(self, *, timeout_seconds: float | None = None) -> int:
        """Wait for active requests to drain before a model transition."""

        deadline = time.monotonic() + (timeout_seconds or self.config.rag_model_swap_drain_timeout)
        drained_at_start = self.state.active_requests
        while self.state.active_requests > 0:
            if time.monotonic() >= deadline:
                raise ModelSwapError(
                    f"timed out draining {self.state.active_requests} active model requests"
                )
            time.sleep(self.drain_poll_seconds)
        self.state.drained_requests += drained_at_start
        return drained_at_start

    def status(self) -> dict[str, str | bool | int | list[str] | None]:
        """Return stable model swap status for operator surfaces."""

        return {
            "enabled": bool(self.config.rag_model_swap_enabled),
            "active_model": self.state.active_model,
            "previous_model": self.state.previous_model,
            "allowed_models": sorted(self._allowed_models()),
            "downloaded_models": sorted(self.state.downloaded_models),
            "active_requests": self.state.active_requests,
            "drained_requests": self.state.drained_requests,
        }

    def _require_enabled(self) -> None:
        if not self.config.rag_model_swap_enabled:
            raise ModelSwapDisabledError(
                "model variant swapping is disabled; set RAG_MODEL_SWAP_ENABLED=true and run an explicit admin command"
            )

    def _allowed_models(self) -> set[str]:
        return {
            part.strip()
            for part in self.config.rag_model_swap_allowed_models.split(",")
            if part.strip()
        }

    @staticmethod
    def _normalize_model_id(model_id: str) -> str:
        normalized = model_id.strip()
        if not normalized:
            raise ValueError("model_id must not be empty")
        return normalized


__all__ = [
    "ModelDownloadBackend",
    "ModelPreflightError",
    "ModelPreflightResult",
    "ModelSwapDisabledError",
    "ModelSwapError",
    "ModelSwapManager",
    "ModelSwapResult",
    "ModelSwapState",
]
