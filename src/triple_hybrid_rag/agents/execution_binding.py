"""Opaque bindings for resumable executions using effective runtime configuration."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime

from triple_hybrid_rag.config import RAGConfig


def configuration_fingerprint(config: RAGConfig) -> str:
    """Bind all effective settings without persisting their possibly secret values."""

    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def interrupted_elapsed_ms(started_at: object, started_elapsed_ms: object) -> int:
    """Conservatively charge an interrupted operation, including unobserved downtime.

    A hard process failure cannot run a finalizer. Persisting an active timestamp
    before effects prevents restarting the process from renewing its time budget.
    """

    if (
        not isinstance(started_at, str)
        or type(started_elapsed_ms) is not int
        or started_elapsed_ms < 0
    ):
        raise ValueError("interrupted budget checkpoint is malformed")
    try:
        started = datetime.fromisoformat(started_at)
        if started.tzinfo is None:
            raise ValueError("timestamp has no timezone")
        duration = math.ceil((datetime.now(UTC) - started).total_seconds() * 1000)
        if duration < 0:
            raise ValueError("timestamp is in the future")
    except ValueError as exc:
        raise ValueError("interrupted budget checkpoint is malformed") from exc
    return started_elapsed_ms + duration
