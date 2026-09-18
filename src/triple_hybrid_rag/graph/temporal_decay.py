"""Deterministic temporal decay for graph fact confidence scores.

The helpers in this module are dependency-light and require callers to provide
explicit timestamps. This keeps retrieval and voting integrations reproducible
in tests and rollback-safe when the feature flag is disabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum


class DecayFunction(str, Enum):
    """Supported temporal decay functions."""

    EXPONENTIAL = "exponential"


class InformationType(str, Enum):
    """Information classes with fixed temporal half-lives."""

    BREAKING_NEWS = "breaking_news"
    MARKET_DATA = "market_data"
    POLICY = "policy"
    STRUCTURAL = "structural"


INFORMATION_TYPE_HALF_LIVES: dict[InformationType, timedelta] = {
    InformationType.BREAKING_NEWS: timedelta(hours=5),
    InformationType.MARKET_DATA: timedelta(hours=24),
    InformationType.POLICY: timedelta(days=7),
    InformationType.STRUCTURAL: timedelta(days=365),
}


@dataclass(frozen=True)
class TemporalDecayPolicy:
    """Configuration object for applying temporal decay safely.

    Args:
        enabled: Whether decay should affect confidence scores. Defaults to
            disabled so constructing the policy cannot alter retrieval behavior.
        decay_function: Decay function to use when enabled.
    """

    enabled: bool = False
    decay_function: DecayFunction = DecayFunction.EXPONENTIAL

    @classmethod
    def from_config(cls, config: object) -> TemporalDecayPolicy:
        """Create a policy from any settings object with the project flag."""

        return cls(enabled=bool(getattr(config, "rag_temporal_decay_enabled", False)))

    def decay_factor(
        self,
        *,
        information_type: InformationType | str,
        fact_timestamp: datetime,
        reference_timestamp: datetime,
    ) -> float:
        """Return the effective factor for this policy at the reference time."""

        if not self.enabled:
            return 1.0
        return temporal_decay_factor(
            information_type=information_type,
            fact_timestamp=fact_timestamp,
            reference_timestamp=reference_timestamp,
            decay_function=self.decay_function,
        )

    def decayed_confidence(
        self,
        *,
        confidence: float,
        information_type: InformationType | str,
        fact_timestamp: datetime,
        reference_timestamp: datetime,
    ) -> float:
        """Apply this policy to one fact confidence score."""

        return apply_temporal_decay(
            confidence=confidence,
            information_type=information_type,
            fact_timestamp=fact_timestamp,
            reference_timestamp=reference_timestamp,
            enabled=self.enabled,
            decay_function=self.decay_function,
        )


def half_life_for_information_type(information_type: InformationType | str) -> timedelta:
    """Return the fixed half-life for a supported information type.

    Args:
        information_type: One of ``breaking_news``, ``market_data``, ``policy``,
            or ``structural``.

    Returns:
        The exact configured half-life for the type.

    Raises:
        ValueError: If the information type is unsupported.
    """

    resolved_type = _resolve_information_type(information_type)
    return INFORMATION_TYPE_HALF_LIVES[resolved_type]


def temporal_decay_factor(
    *,
    information_type: InformationType | str,
    fact_timestamp: datetime,
    reference_timestamp: datetime,
    decay_function: DecayFunction | str = DecayFunction.EXPONENTIAL,
) -> float:
    """Return a deterministic decay factor in the range ``0.0`` to ``1.0``.

    Args:
        information_type: Information class that selects the fixed half-life.
        fact_timestamp: Time associated with the fact or evidence.
        reference_timestamp: Explicit retrieval/voting time used as the decay
            reference.
        decay_function: Decay function to apply. Currently ``exponential``.

    Returns:
        ``0.5 ** (age / half_life)`` for the selected information type.

    Raises:
        ValueError: If timestamps are inverted or the type/function is invalid.
    """

    resolved_function = _resolve_decay_function(decay_function)
    if fact_timestamp > reference_timestamp:
        raise ValueError("fact_timestamp cannot be after reference_timestamp")

    age_seconds = (reference_timestamp - fact_timestamp).total_seconds()
    half_life_seconds = half_life_for_information_type(information_type).total_seconds()
    if resolved_function is DecayFunction.EXPONENTIAL:
        return float(0.5 ** (age_seconds / half_life_seconds))
    raise ValueError(f"unsupported decay_function: {resolved_function.value}")


def apply_temporal_decay(
    *,
    confidence: float,
    information_type: InformationType | str,
    fact_timestamp: datetime,
    reference_timestamp: datetime,
    enabled: bool = True,
    decay_function: DecayFunction | str = DecayFunction.EXPONENTIAL,
) -> float:
    """Apply temporal decay to a unit-interval fact confidence score.

    Args:
        confidence: Original fact confidence between ``0.0`` and ``1.0``.
        information_type: Information class that selects the fixed half-life.
        fact_timestamp: Time associated with the fact or evidence.
        reference_timestamp: Explicit retrieval/voting time used as the decay
            reference.
        enabled: When ``False``, return the validated confidence unchanged.
        decay_function: Decay function to apply when enabled.

    Returns:
        The original confidence multiplied by the decay factor, or the original
        confidence when disabled.

    Raises:
        ValueError: If confidence, timestamps, type, or function are invalid.
    """

    _validate_confidence(confidence)
    if not enabled:
        return float(confidence)
    return float(
        confidence
        * temporal_decay_factor(
            information_type=information_type,
            fact_timestamp=fact_timestamp,
            reference_timestamp=reference_timestamp,
            decay_function=decay_function,
        )
    )


def apply_temporal_decay_to_fact(
    fact: object,
    *,
    information_type: InformationType | str,
    reference_timestamp: datetime,
    timestamp_attribute: str = "t_valid",
    enabled: bool = True,
    decay_function: DecayFunction | str = DecayFunction.EXPONENTIAL,
) -> float:
    """Apply temporal decay to a fact-like object with confidence and timestamp fields."""

    confidence = getattr(fact, "confidence", None)
    fact_timestamp = getattr(fact, timestamp_attribute, None)
    if not isinstance(confidence, int | float):
        raise ValueError("fact confidence must be numeric")
    if not isinstance(fact_timestamp, datetime):
        raise ValueError(f"fact {timestamp_attribute} must be a datetime")
    return apply_temporal_decay(
        confidence=float(confidence),
        information_type=information_type,
        fact_timestamp=fact_timestamp,
        reference_timestamp=reference_timestamp,
        enabled=enabled,
        decay_function=decay_function,
    )


def _resolve_information_type(information_type: InformationType | str) -> InformationType:
    if isinstance(information_type, InformationType):
        return information_type
    try:
        return InformationType(str(information_type))
    except ValueError as exc:
        supported = ", ".join(item.value for item in InformationType)
        raise ValueError(
            f"unsupported information_type: {information_type!r}; expected {supported}"
        ) from exc


def _resolve_decay_function(decay_function: DecayFunction | str) -> DecayFunction:
    if isinstance(decay_function, DecayFunction):
        return decay_function
    try:
        return DecayFunction(str(decay_function))
    except ValueError as exc:
        supported = ", ".join(item.value for item in DecayFunction)
        raise ValueError(
            f"unsupported decay_function: {decay_function!r}; expected {supported}"
        ) from exc


def _validate_confidence(confidence: float) -> None:
    if confidence < 0.0 or confidence > 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")
