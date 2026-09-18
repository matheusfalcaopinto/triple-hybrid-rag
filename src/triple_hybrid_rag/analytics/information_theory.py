"""Dependency-light information theory metrics for categorical signals.

The engine is intentionally infrastructure-free:
- Estimates empirical label distributions from finite categorical observations.
- Computes Shannon entropy, mutual information, and KL divergence deterministically.
- Serializes stable rounded metrics for dashboard and API responses.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, log2
from typing import Any

Label = str | int | float | bool
Distribution = Mapping[str, float]


@dataclass(frozen=True)
class InformationTheoryConfig:
    """Configuration for categorical information theory metrics.

    Args:
        observations: Primary categorical observations used for entropy and KL.
        paired_observations: Optional aligned observations used for mutual information.
        reference_distribution: Optional reference distribution used for ``KL(P || Q)``.

    Raises:
        ValueError: If observations, paired observations, or distributions are invalid.
    """

    observations: Sequence[Label]
    paired_observations: Sequence[Label] | None = None
    reference_distribution: Distribution | None = None

    def __post_init__(self) -> None:
        normalized_observations = _normalize_labels(self.observations, "observations")
        object.__setattr__(self, "observations", normalized_observations)

        if self.paired_observations is not None:
            normalized_paired = _normalize_labels(self.paired_observations, "paired_observations")
            if len(normalized_paired) != len(normalized_observations):
                raise ValueError("paired_observations must match observations length")
            object.__setattr__(self, "paired_observations", normalized_paired)

        if self.reference_distribution is not None:
            normalized_reference = _normalize_distribution(
                self.reference_distribution,
                "reference_distribution",
            )
            missing_labels = set(normalized_observations) - set(normalized_reference)
            if missing_labels:
                missing = ", ".join(sorted(missing_labels))
                raise ValueError(f"reference_distribution missing observed labels: {missing}")
            object.__setattr__(self, "reference_distribution", normalized_reference)


@dataclass(frozen=True)
class InformationTheoryResult:
    """Information theory metric output for categorical observations."""

    config: InformationTheoryConfig
    label_distribution: dict[str, float]
    paired_distribution: dict[str, float] | None = None
    joint_distribution: dict[str, dict[str, float]] | None = None

    @property
    def sample_count(self) -> int:
        """Return the number of primary observations."""

        return len(self.config.observations)

    @property
    def entropy(self) -> float:
        """Return Shannon entropy of the primary empirical distribution in bits."""

        return shannon_entropy(self.label_distribution)

    @property
    def mutual_information(self) -> float | None:
        """Return mutual information in bits when paired observations are configured."""

        if self.paired_distribution is None or self.joint_distribution is None:
            return None
        return mutual_information(
            self.joint_distribution, self.label_distribution, self.paired_distribution
        )

    @property
    def kl_divergence(self) -> float | None:
        """Return ``KL(P || Q)`` in bits when a reference distribution is configured."""

        if self.config.reference_distribution is None:
            return None
        return kl_divergence(self.label_distribution, self.config.reference_distribution)

    def to_record(self) -> dict[str, Any]:
        """Serialize information theory metrics for API responses."""

        record: dict[str, Any] = {
            "model": "empirical_categorical_information_theory",
            "sample_count": self.sample_count,
            "label_distribution": _rounded_distribution(self.label_distribution),
            "entropy": _rounded(self.entropy),
            "entropy_units": "bits",
            "external_services_used": False,
        }
        if self.paired_distribution is not None and self.joint_distribution is not None:
            record["paired_distribution"] = _rounded_distribution(self.paired_distribution)
            record["joint_distribution"] = {
                label: _rounded_distribution(conditional)
                for label, conditional in sorted(self.joint_distribution.items())
            }
            record["mutual_information"] = _rounded(self.mutual_information or 0.0)
            record["mutual_information_units"] = "bits"
        if self.config.reference_distribution is not None:
            record["reference_distribution"] = _rounded_distribution(
                dict(self.config.reference_distribution)
            )
            record["kl_divergence"] = _rounded(self.kl_divergence or 0.0)
            record["kl_divergence_units"] = "bits"
        return record


def analyze_information_metrics(config: InformationTheoryConfig) -> InformationTheoryResult:
    """Compute deterministic information theory metrics for categorical observations."""

    label_distribution = empirical_distribution(config.observations)
    paired_distribution: dict[str, float] | None = None
    joint_distribution: dict[str, dict[str, float]] | None = None
    if config.paired_observations is not None:
        paired_distribution = empirical_distribution(config.paired_observations)
        joint_distribution = empirical_joint_distribution(
            config.observations, config.paired_observations
        )
    return InformationTheoryResult(
        config=config,
        label_distribution=label_distribution,
        paired_distribution=paired_distribution,
        joint_distribution=joint_distribution,
    )


def run_information_metrics(
    observations: Sequence[Label],
    *,
    paired_observations: Sequence[Label] | None = None,
    reference_distribution: Distribution | None = None,
) -> InformationTheoryResult:
    """Convenience wrapper for empirical information theory metrics."""

    return analyze_information_metrics(
        InformationTheoryConfig(
            observations=observations,
            paired_observations=paired_observations,
            reference_distribution=reference_distribution,
        )
    )


def empirical_distribution(observations: Sequence[Label]) -> dict[str, float]:
    """Return a normalized empirical distribution for categorical observations."""

    labels = _normalize_labels(observations, "observations")
    counts = Counter(labels)
    total = float(len(labels))
    return {label: count / total for label, count in sorted(counts.items())}


def empirical_joint_distribution(
    observations: Sequence[Label],
    paired_observations: Sequence[Label],
) -> dict[str, dict[str, float]]:
    """Return a normalized joint distribution for aligned categorical observations."""

    labels = _normalize_labels(observations, "observations")
    paired_labels = _normalize_labels(paired_observations, "paired_observations")
    if len(labels) != len(paired_labels):
        raise ValueError("paired_observations must match observations length")

    counts: dict[str, Counter[str]] = {}
    for label, paired_label in zip(labels, paired_labels, strict=True):
        counts.setdefault(label, Counter())[paired_label] += 1

    total = float(len(labels))
    return {
        label: {
            paired_label: count / total for paired_label, count in sorted(paired_counts.items())
        }
        for label, paired_counts in sorted(counts.items())
    }


def shannon_entropy(distribution: Distribution) -> float:
    """Return Shannon entropy in bits for a probability distribution."""

    probabilities = _normalize_distribution(distribution, "distribution")
    return -sum(probability * log2(probability) for probability in probabilities.values())


def mutual_information(
    joint_distribution: Mapping[str, Distribution],
    left_distribution: Distribution,
    right_distribution: Distribution,
) -> float:
    """Return mutual information in bits for a joint and marginal distributions."""

    normalized_left = _normalize_distribution(left_distribution, "left_distribution")
    normalized_right = _normalize_distribution(right_distribution, "right_distribution")
    normalized_joint = _normalize_joint_distribution(joint_distribution)

    score = 0.0
    for left_label, right_values in normalized_joint.items():
        if left_label not in normalized_left:
            raise ValueError(
                f"joint_distribution label {left_label!r} missing from left_distribution"
            )
        for right_label, joint_probability in right_values.items():
            if right_label not in normalized_right:
                raise ValueError(
                    f"joint_distribution label {right_label!r} missing from right_distribution"
                )
            denominator = normalized_left[left_label] * normalized_right[right_label]
            score += joint_probability * log2(joint_probability / denominator)
    return score


def kl_divergence(distribution: Distribution, reference_distribution: Distribution) -> float:
    """Return Kullback-Leibler divergence ``KL(P || Q)`` in bits."""

    left = _normalize_distribution(distribution, "distribution")
    right = _normalize_distribution(reference_distribution, "reference_distribution")
    missing_labels = set(left) - set(right)
    if missing_labels:
        missing = ", ".join(sorted(missing_labels))
        raise ValueError(f"reference_distribution missing distribution labels: {missing}")
    return sum(
        probability * log2(probability / right[label]) for label, probability in left.items()
    )


def _normalize_labels(observations: Sequence[Label], name: str) -> tuple[str, ...]:
    labels = tuple(_normalize_label(label, name) for label in observations)
    if not labels:
        raise ValueError(f"{name} must contain at least one observation")
    return labels


def _normalize_label(label: Label, name: str) -> str:
    if isinstance(label, bool):
        return str(label).lower()
    if isinstance(label, int):
        return str(label)
    if isinstance(label, float):
        if not isfinite(label):
            raise ValueError(f"{name} labels must be finite")
        return format(label, ".12g")
    if isinstance(label, str):
        normalized = label.strip()
        if not normalized:
            raise ValueError(f"{name} labels must be non-empty")
        return normalized
    raise ValueError(f"{name} labels must be strings, numbers, or booleans")


def _normalize_distribution(distribution: Distribution, name: str) -> dict[str, float]:
    if not distribution:
        raise ValueError(f"{name} must contain at least one label")
    normalized: dict[str, float] = {}
    total = 0.0
    for raw_label, raw_probability in distribution.items():
        label = _normalize_label(raw_label, name)
        probability = float(raw_probability)
        if not isfinite(probability):
            raise ValueError(f"{name} probabilities must be finite")
        if probability <= 0.0:
            raise ValueError(f"{name} probabilities must be greater than 0.0")
        normalized[label] = normalized.get(label, 0.0) + probability
        total += probability
    if total <= 0.0:
        raise ValueError(f"{name} probabilities must sum to greater than 0.0")
    return {label: probability / total for label, probability in sorted(normalized.items())}


def _normalize_joint_distribution(
    joint_distribution: Mapping[str, Distribution],
) -> dict[str, dict[str, float]]:
    if not joint_distribution:
        raise ValueError("joint_distribution must contain at least one label")
    normalized: dict[str, dict[str, float]] = {}
    total = 0.0
    for raw_left_label, raw_right_distribution in joint_distribution.items():
        left_label = _normalize_label(raw_left_label, "joint_distribution")
        if not raw_right_distribution:
            raise ValueError("joint_distribution nested distributions must be non-empty")
        normalized[left_label] = {}
        for raw_right_label, raw_probability in raw_right_distribution.items():
            right_label = _normalize_label(raw_right_label, "joint_distribution")
            probability = float(raw_probability)
            if not isfinite(probability):
                raise ValueError("joint_distribution probabilities must be finite")
            if probability <= 0.0:
                raise ValueError("joint_distribution probabilities must be greater than 0.0")
            normalized[left_label][right_label] = (
                normalized[left_label].get(right_label, 0.0) + probability
            )
            total += probability
    if total <= 0.0:
        raise ValueError("joint_distribution probabilities must sum to greater than 0.0")
    return {
        left_label: {
            right_label: probability / total
            for right_label, probability in sorted(right_distribution.items())
        }
        for left_label, right_distribution in sorted(normalized.items())
    }


def _rounded_distribution(distribution: Distribution) -> dict[str, float]:
    return {label: _rounded(probability) for label, probability in sorted(distribution.items())}


def _rounded(value: float) -> float:
    rounded = round(float(value), 10)
    return 0.0 if rounded == -0.0 else rounded


@dataclass(frozen=True)
class AgentDisagreement:
    """Compatibility facade for pairwise agent disagreement metrics."""

    distributions: dict[str, dict[str, float]]

    @classmethod
    def from_signals(cls, agent_signals: Mapping[str, Sequence[Label]]) -> AgentDisagreement:
        if not agent_signals:
            raise ValueError("agent_signals must contain at least one agent")
        distributions = {
            str(agent): empirical_distribution(signals)
            for agent, signals in sorted(agent_signals.items())
        }
        return cls(distributions)

    @property
    def agents(self) -> tuple[str, ...]:
        return tuple(self.distributions)

    @property
    def entropies(self) -> dict[str, float]:
        return {
            agent: _rounded(shannon_entropy(dist)) for agent, dist in self.distributions.items()
        }

    @property
    def pairwise_kl(self) -> dict[str, dict[str, float]]:
        return {
            left: {
                right: 0.0 if left == right else _rounded(_kl_with_smoothing(left_dist, right_dist))
                for right, right_dist in self.distributions.items()
            }
            for left, left_dist in self.distributions.items()
        }

    @property
    def pairwise_js(self) -> dict[str, dict[str, float]]:
        return {
            left: {
                right: 0.0 if left == right else _rounded(_js_divergence(left_dist, right_dist))
                for right, right_dist in self.distributions.items()
            }
            for left, left_dist in self.distributions.items()
        }

    @property
    def mean_pairwise_disagreement(self) -> float:
        values = [
            self.pairwise_js[left][right]
            for index, left in enumerate(self.agents)
            for right in self.agents[index + 1 :]
        ]
        return _rounded(sum(values) / len(values)) if values else 0.0

    @property
    def disagreement_ranking(self) -> list[dict[str, Any]]:
        pairs: list[dict[str, Any]] = [
            {
                "agents": (left, right),
                "jensen_shannon": self.pairwise_js[left][right],
            }
            for index, left in enumerate(self.agents)
            for right in self.agents[index + 1 :]
        ]
        pairs.sort(key=lambda item: float(item["jensen_shannon"]), reverse=True)
        for rank, item in enumerate(pairs, start=1):
            item["rank"] = rank
        return pairs

    def entropy(self, agent: str) -> float:
        if agent not in self.distributions:
            raise KeyError(agent)
        return _rounded(shannon_entropy(self.distributions[agent]))

    def kl_divergence(self, left_agent: str, right_agent: str) -> float:
        self._require_agent(left_agent)
        self._require_agent(right_agent)
        if left_agent == right_agent:
            return 0.0
        return _rounded(
            _kl_with_smoothing(self.distributions[left_agent], self.distributions[right_agent])
        )

    def jensen_shannon_divergence(self, left_agent: str, right_agent: str) -> float:
        self._require_agent(left_agent)
        self._require_agent(right_agent)
        if left_agent == right_agent:
            return 0.0
        return _rounded(
            _js_divergence(self.distributions[left_agent], self.distributions[right_agent])
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "model": "enhanced_agent_disagreement_information_theory",
            "agents": list(self.agents),
            "entropies": self.entropies,
            "pairwise_kl_divergence": self.pairwise_kl,
            "pairwise_jensen_shannon": self.pairwise_js,
            "mean_pairwise_disagreement": self.mean_pairwise_disagreement,
            "disagreement_ranking": self.disagreement_ranking,
            "external_services_used": False,
        }

    def _require_agent(self, agent: str) -> None:
        if agent not in self.distributions:
            raise KeyError(agent)


def run_enhanced_information_metrics(
    agent_signals: Mapping[str, Sequence[Label]],
) -> AgentDisagreement:
    return AgentDisagreement.from_signals(agent_signals)


def _kl_with_smoothing(left: Distribution, right: Distribution) -> float:
    labels = sorted(set(left).union(right))
    epsilon = 1.0e-12
    left_values = {label: float(left.get(label, 0.0)) + epsilon for label in labels}
    right_values = {label: float(right.get(label, 0.0)) + epsilon for label in labels}
    return kl_divergence(left_values, right_values)


def _js_divergence(left: Distribution, right: Distribution) -> float:
    labels = sorted(set(left).union(right))
    midpoint = {
        label: (float(left.get(label, 0.0)) + float(right.get(label, 0.0))) / 2.0
        for label in labels
    }
    return (_kl_with_smoothing(left, midpoint) + _kl_with_smoothing(right, midpoint)) / 2.0
