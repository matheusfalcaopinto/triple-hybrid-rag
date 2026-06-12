from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from triple_hybrid_rag.analytics.monte_carlo_enhanced import (
    ENHANCED_DEFAULT_PATHS,
    ConvergenceDiagnostics,
    MonteCarloEnhanced,
    MonteCarloEnhancedConfig,
    run_monte_carlo_enhanced,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(**overrides: Any) -> MonteCarloEnhancedConfig:
    """Create a config with small path/step counts for fast tests."""
    defaults: dict[str, Any] = {
        "path_count": 10_000,
        "steps": 8,
        "seed": 99,
        "distribution": "normal",
        "num_chains": 2,
    }
    defaults.update(overrides)
    return MonteCarloEnhancedConfig(**defaults)


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_config_defaults_to_10k_paths() -> None:
    config = MonteCarloEnhancedConfig()
    assert config.path_count == ENHANCED_DEFAULT_PATHS
    assert config.distribution == "lognormal"
    assert config.num_chains == 4


def test_config_rejects_invalid_path_count() -> None:
    with pytest.raises(ValueError, match="path_count"):
        MonteCarloEnhancedConfig(path_count=0)


def test_config_rejects_invalid_distribution() -> None:
    with pytest.raises(ValueError, match="distribution"):
        MonteCarloEnhancedConfig(distribution="cauchy")  # type: ignore[arg-type]


def test_config_rejects_low_student_t_df() -> None:
    with pytest.raises(ValueError, match="student_t_df"):
        MonteCarloEnhancedConfig(distribution="student_t", student_t_df=1.5)


# ---------------------------------------------------------------------------
# Simulation: paths generated
# ---------------------------------------------------------------------------


def test_enhanced_sim_generates_correct_path_count() -> None:
    """With 2 chains × 10K paths, terminal_values has 20K entries."""
    config = _make_config(path_count=10_000, num_chains=2)
    result = run_monte_carlo_enhanced(config)
    assert result.path_count == 20_000  # 2 chains × 10K
    assert result.terminal_values.size == 20_000
    assert result.config.path_count == 10_000


def test_enhanced_sim_seed_reproducibility() -> None:
    config = _make_config(path_count=10_000, seed=7)
    first = run_monte_carlo_enhanced(config)
    second = run_monte_carlo_enhanced(config)
    assert np.array_equal(first.terminal_values, second.terminal_values)


def test_enhanced_sim_different_seeds_diverge() -> None:
    first = run_monte_carlo_enhanced(_make_config(path_count=10_000, seed=7))
    second = run_monte_carlo_enhanced(_make_config(path_count=10_000, seed=8))
    assert not np.array_equal(first.terminal_values, second.terminal_values)


# ---------------------------------------------------------------------------
# Multi-distribution support
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "distribution",
    ["normal", "lognormal", "student_t"],
)
def test_enhanced_sim_all_distributions_run(distribution: str) -> None:
    """Each distribution successfully generates terminal values."""
    config = _make_config(path_count=10_000, distribution=distribution)
    result = run_monte_carlo_enhanced(config)
    assert result.terminal_values.size == 20_000  # 2 chains × 10K
    assert result.config.distribution == distribution


def test_lognormal_produces_positive_values() -> None:
    """Lognormal innovations with standardised centering still yield >0 terminals."""
    config = _make_config(
        path_count=10_000, steps=24, distribution="lognormal", seed=1
    )
    result = run_monte_carlo_enhanced(config)
    assert np.all(result.terminal_values > 0.0)


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------


def test_enhanced_sim_confidence_intervals_present() -> None:
    result = run_monte_carlo_enhanced(_make_config(path_count=10_000))
    ci_dict = result.confidence_intervals.to_dict()
    assert "levels" in ci_dict
    assert "intervals" in ci_dict
    for key in ("ci_90", "ci_95", "ci_99"):
        interval = ci_dict["intervals"][key]
        assert float(interval["lower"]) <= float(interval["upper"])


def test_enhanced_sim_ci_95_is_ordered() -> None:
    """95% CI lower <= median <= upper."""
    result = run_monte_carlo_enhanced(
        _make_config(path_count=10_000, steps=12, seed=42)
    )
    ci_95 = result.confidence_intervals.intervals["ci_95"]
    lower = float(ci_95["lower"])
    upper = float(ci_95["upper"])
    median = float(np.median(result.terminal_values))
    assert lower <= median <= upper


# ---------------------------------------------------------------------------
# Convergence diagnostics
# ---------------------------------------------------------------------------


def test_enhanced_sim_convergence_diagnostics() -> None:
    result = run_monte_carlo_enhanced(
        _make_config(path_count=10_000, steps=20, num_chains=4, seed=123)
    )
    diag = result.convergence
    assert isinstance(diag, ConvergenceDiagnostics)
    assert diag.converged
    assert diag.r_hat < 1.5
    assert diag.effective_sample_size > 0


def test_enhanced_sim_multi_chains_produce_diagnostics() -> None:
    """Multi-chain simulation yields valid convergence diagnostics."""
    result = run_monte_carlo_enhanced(
        _make_config(path_count=10_000, num_chains=2, seed=42)
    )
    assert not np.isnan(result.convergence.r_hat)


# ---------------------------------------------------------------------------
# Path aggregation (terminal stats)
# ---------------------------------------------------------------------------


def test_enhanced_sim_terminal_stats() -> None:
    result = run_monte_carlo_enhanced(
        _make_config(
            path_count=10_000, steps=16, seed=555, distribution="normal"
        )
    )
    record = result.to_record()
    terminal = record["terminal_distribution"]
    assert terminal["mean"] > 0.0
    assert terminal["std_dev"] >= 0.0
    assert terminal["min"] <= terminal["mean"] <= terminal["max"]
    assert (
        terminal["percentiles"]["p5"]
        <= terminal["percentiles"]["p50"]
        <= terminal["percentiles"]["p95"]
    )
    assert "skewness" in terminal
    assert "excess_kurtosis" in terminal


def test_enhanced_sim_to_record_shape() -> None:
    result = run_monte_carlo_enhanced(
        _make_config(path_count=10_000, seed=1, distribution="lognormal")
    )
    record = result.to_record()
    assert record["model"] == "enhanced_lognormal"
    assert record["distribution"] == "lognormal"
    assert record["path_count"] == 20_000  # 2 chains × 10K
    assert record["external_services_used"] is False
    assert "terminal_distribution" in record
    assert "confidence_intervals" in record
    assert "convergence_diagnostics" in record


# ---------------------------------------------------------------------------
# Disabled mode via config gate
# ---------------------------------------------------------------------------


def test_enhanced_disabled_returns_degraded_response() -> None:
    """When config flag is False, async run() returns the disabled dict.

    The ``enabled`` property imports ``get_settings`` from
    ``triple_hybrid_rag.config``, so we patch there.
    """
    engine = MonteCarloEnhanced()

    class FakeSettings:
        rag_monte_carlo_enhanced_enabled: bool = False

    with patch(
        "triple_hybrid_rag.config.get_settings",
        return_value=FakeSettings(),
    ):
        result = asyncio.run(engine.run())

    assert isinstance(result, dict)
    assert result["enabled"] is False
    assert "Feature disabled via config" in result["reason"]


def test_enhanced_class_enabled_property() -> None:
    """enabled property returns boolean from config."""
    engine = MonteCarloEnhanced()

    class FakeSettingsEnabled:
        rag_monte_carlo_enhanced_enabled: bool = True

    class FakeSettingsDisabled:
        rag_monte_carlo_enhanced_enabled: bool = False

    with patch(
        "triple_hybrid_rag.config.get_settings",
        return_value=FakeSettingsEnabled(),
    ):
        engine._enabled = None  # reset cache
        assert engine.enabled is True

    with patch(
        "triple_hybrid_rag.config.get_settings",
        return_value=FakeSettingsDisabled(),
    ):
        engine._enabled = None  # reset cache
        assert engine.enabled is False
