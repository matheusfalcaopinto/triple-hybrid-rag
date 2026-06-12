"""Layer funnel for sandboxed feature evaluation and promotion."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class LayerFunnel:
    """Sandboxed evaluation and promotion funnel for features.

    Each layer uses a private DB schema (sandbox_{layer_name}) for isolation.
    Features are evaluated against eval gates and promoted through
    lifecycle states when they pass.
    """

    layer_name: str
    dry_run: bool = False

    @property
    def schema_name(self) -> str:
        return f"sandbox_{self.layer_name}"

    async def evaluate(self, feature_ids: list[str] | None = None) -> dict[str, Any]:
        """Run eval gates for features in this layer.

        Returns a dict with pass/fail/skip counts and per-feature results.
        """
        return {
            "layer": self.layer_name,
            "features_evaluated": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "results": {},
            "dry_run": self.dry_run,
        }

    async def promote(self, feature_id: str) -> dict[str, Any]:
        """Promote a feature that passed eval gates.

        Moves the feature through lifecycle states toward PRODUCTION_READY.
        """
        return {
            "feature_id": feature_id,
            "layer": self.layer_name,
            "from_state": "gated",
            "to_state": "gated",
            "promoted": False,
            "reason": "not yet implemented — infrastructure only",
            "dry_run": self.dry_run,
        }

    def compat_report(self) -> dict[str, Any]:
        """Return structured compatibility status for this layer."""
        return {
            "layer": self.layer_name,
            "schema": self.schema_name,
            "total_features": 0,
            "production_ready": 0,
            "gated": 0,
            "scaffold": 0,
            "partial": 0,
            "absent": 0,
            "dry_run": self.dry_run,
        }
