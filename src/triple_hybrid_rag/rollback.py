"""Disable-only rollback contract for runtime feature capabilities.

Rollback is intentionally local and non-destructive: it computes safe config
overrides and capability lifecycle effects without deleting data, changing
schema, starting jobs, or contacting external providers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from triple_hybrid_rag.capabilities import (
    CAPABILITY_REGISTRY,
    CapabilityKind,
    CapabilityLifecycle,
    GateEvidenceValue,
    resolve_capability,
)
from triple_hybrid_rag.config import RAGConfig, get_feature_flag_report, get_settings
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding

REQUIRED_BASELINE_FEATURES: frozenset[str] = frozenset(
    {
        "postgres_vector",
        "lexical_retrieval",
        "semantic_retrieval",
        "graph_retrieval",
        "tenant_policy",
    }
)
BASELINE_RETRIEVAL_FLAGS: tuple[str, ...] = (
    "rag_lexical_enabled",
    "rag_semantic_enabled",
    "rag_graph_enabled",
)


@dataclass(frozen=True)
class FeatureRollbackSnapshot:
    """Stable feature state captured before or after rollback."""

    feature_id: str
    config_flag: str | None
    requested_enabled: bool
    effective_enabled: bool
    reason: str
    lifecycle_state: str
    rollback_state: str | None

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible snapshot data."""

        return {
            "feature_id": self.feature_id,
            "config_flag": self.config_flag,
            "requested_enabled": self.requested_enabled,
            "effective_enabled": self.effective_enabled,
            "reason": self.reason,
            "lifecycle_state": self.lifecycle_state,
            "rollback_state": self.rollback_state,
        }


@dataclass(frozen=True)
class BaselineSafetyReport:
    """Local verification that baseline retrieval flags remain enabled."""

    safe: bool
    enabled_flags: tuple[str, ...]
    disabled_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible baseline safety data."""

        return {
            "safe": self.safe,
            "enabled_flags": list(self.enabled_flags),
            "disabled_flags": list(self.disabled_flags),
        }


@dataclass(frozen=True)
class RollbackResult:
    """Result of a disable-only feature rollback."""

    feature_id: str
    config_overrides: dict[str, bool]
    before: FeatureRollbackSnapshot
    after: FeatureRollbackSnapshot
    effective_lifecycle_state: str
    baseline_safety: BaselineSafetyReport
    rollback_path: str

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible rollback result data."""

        return {
            "feature_id": self.feature_id,
            "config_overrides": dict(self.config_overrides),
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "effective_lifecycle_state": self.effective_lifecycle_state,
            "baseline_safety": self.baseline_safety.to_dict(),
            "rollback_path": self.rollback_path,
        }


class RollbackRejectedError(ValueError):
    """Raised when a requested rollback violates the rollback contract."""


class RollbackManager:
    """Manage disable-only rollback state changes for capability features."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        eval_gate_status: Mapping[str, GateEvidenceValue] | None = None,
        eval_gate_binding: EvalGateBinding | None = None,
    ) -> None:
        """Create a manager using local config and optional eval evidence.

        Args:
            config: Runtime configuration snapshot. Defaults to repository settings.
            eval_gate_status: Optional deterministic gate evidence for tests/operators.
        """

        self.config: RAGConfig = config or get_settings()
        self.eval_gate_status: dict[str, GateEvidenceValue] = dict(eval_gate_status or {})
        self.eval_gate_binding = eval_gate_binding
        self._rolled_back: dict[str, RollbackResult] = {}

    def snapshot(self) -> dict[str, FeatureRollbackSnapshot]:
        """Snapshot current registry-backed feature states."""

        report = get_feature_flag_report(
            self.config,
            eval_gate_status=self.eval_gate_status,
            eval_gate_binding=self.eval_gate_binding,
        )
        capabilities = cast(Mapping[str, Mapping[str, object]], report["capabilities"])
        features: dict[str, FeatureRollbackSnapshot] = {}
        for feature_id, feature in capabilities.items():
            rollback_state = feature.get("rollback_state")
            features[feature_id] = FeatureRollbackSnapshot(
                feature_id=feature_id,
                config_flag=cast(str | None, feature.get("config_flag")),
                requested_enabled=bool(feature["requested_enabled"]),
                effective_enabled=bool(feature["effective_enabled"]),
                reason=str(feature["reason"]),
                lifecycle_state=str(feature["lifecycle_state"]),
                rollback_state=str(rollback_state) if rollback_state is not None else None,
            )
        return features

    def get_rollback_snapshot(self) -> dict[str, FeatureRollbackSnapshot]:
        """Return current feature states for restore planning or inspection."""

        return self.snapshot()

    def verify_baseline_retrieval(self, config: RAGConfig | None = None) -> BaselineSafetyReport:
        """Verify rollback did not disable required local retrieval channels."""

        settings = config or self.config
        enabled_flags = tuple(
            flag for flag in BASELINE_RETRIEVAL_FLAGS if bool(getattr(settings, flag))
        )
        disabled_flags = tuple(
            flag for flag in BASELINE_RETRIEVAL_FLAGS if not bool(getattr(settings, flag))
        )
        return BaselineSafetyReport(
            safe=len(disabled_flags) == 0,
            enabled_flags=enabled_flags,
            disabled_flags=disabled_flags,
        )

    def verify_rollback_safe(self, feature_id: str) -> BaselineSafetyReport:
        """Verify baseline retrieval remains safe after disabling a feature."""

        self._reject_required_feature(feature_id)
        capability = CAPABILITY_REGISTRY.get(feature_id)
        if capability is None:
            raise RollbackRejectedError(f"unknown feature cannot be rolled back: {feature_id}")
        if capability.kind != CapabilityKind.FEATURE:
            raise RollbackRejectedError(
                f"only feature capabilities can be rolled back: {feature_id}"
            )
        if capability.config_flag is None or not hasattr(self.config, capability.config_flag):
            raise RollbackRejectedError(f"feature has no local boolean config flag: {feature_id}")
        if not isinstance(getattr(self.config, capability.config_flag), bool):
            raise RollbackRejectedError(f"feature config flag is not boolean: {feature_id}")

        rollback_config = self.config.model_copy(update={capability.config_flag: False})
        return self.verify_baseline_retrieval(rollback_config)

    def rollback(self, feature_id: str) -> RollbackResult:
        """Disable a rollback-safe feature and report its effective lifecycle state.

        Args:
            feature_id: Capability registry id, such as ``hyde``.

        Returns:
            Deterministic rollback result with config overrides and safety checks.

        Raises:
            RollbackRejectedError: If the feature is required or not rollback-safe.
        """

        self._reject_required_feature(feature_id)
        capability = CAPABILITY_REGISTRY.get(feature_id)
        if capability is None:
            raise RollbackRejectedError(f"unknown feature cannot be rolled back: {feature_id}")
        if capability.kind != CapabilityKind.FEATURE:
            raise RollbackRejectedError(
                f"only feature capabilities can be rolled back: {feature_id}"
            )
        if capability.rollback_state != CapabilityLifecycle.IMPLEMENTED_DISABLED:
            raise RollbackRejectedError(
                f"feature does not declare an implemented_disabled rollback state: {feature_id}"
            )
        if capability.config_flag is None or not hasattr(self.config, capability.config_flag):
            raise RollbackRejectedError(f"feature has no local boolean config flag: {feature_id}")
        if not isinstance(getattr(self.config, capability.config_flag), bool):
            raise RollbackRejectedError(f"feature config flag is not boolean: {feature_id}")

        before = self.snapshot()[feature_id]
        rollback_config = self.config.model_copy(update={capability.config_flag: False})
        baseline_safety = self.verify_baseline_retrieval(rollback_config)
        if not baseline_safety.safe:
            disabled = ", ".join(baseline_safety.disabled_flags)
            raise RollbackRejectedError(
                f"rollback would leave baseline retrieval unsafe: {disabled}"
            )

        resolution = resolve_capability(
            feature_id,
            config=rollback_config,
            eval_gate_status=self.eval_gate_status,
            eval_gate_binding=self.eval_gate_binding,
        )
        after = FeatureRollbackSnapshot(
            feature_id=feature_id,
            config_flag=capability.config_flag,
            requested_enabled=resolution.requested_enabled,
            effective_enabled=resolution.enabled,
            reason=resolution.reason,
            lifecycle_state=capability.lifecycle_state.value,
            rollback_state=capability.rollback_state.value,
        )
        result = RollbackResult(
            feature_id=feature_id,
            config_overrides={capability.config_flag: False},
            before=before,
            after=after,
            effective_lifecycle_state=capability.rollback_state.value,
            baseline_safety=baseline_safety,
            rollback_path=capability.rollback_path,
        )
        self._rolled_back[feature_id] = result
        return result

    def rollback_feature(self, feature_id: str) -> RollbackResult:
        """Disable a rollback-safe feature using the plan-required public API."""

        return self.rollback(feature_id)

    def rolled_back_features(self) -> dict[str, RollbackResult]:
        """Return rollback changes tracked by this manager instance."""

        return dict(self._rolled_back)

    @staticmethod
    def _reject_required_feature(feature_id: str) -> None:
        normalized = feature_id.strip().lower()
        if normalized in REQUIRED_BASELINE_FEATURES:
            raise RollbackRejectedError(
                f"required baseline feature cannot be rolled back: {feature_id}"
            )
