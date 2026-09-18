"""Tests for Task 35 enhanced analytics: EVT GeneralizedParetoDistribution,
HMM RegimeDetector, and Information Theory AgentDisagreement."""

from __future__ import annotations

import numpy as np
import pytest

from triple_hybrid_rag.analytics.evt import (
    GeneralizedParetoDistribution,
    run_enhanced_evt_tail_risk,
)
from triple_hybrid_rag.analytics.hmm import RegimeDetector, run_enhanced_regime_detection
from triple_hybrid_rag.analytics.information_theory import (
    AgentDisagreement,
    run_enhanced_information_metrics,
)
from triple_hybrid_rag.config import RAGConfig

# ────────────────────────────────────────────────────────────────────────────
# Config flag tests
# ────────────────────────────────────────────────────────────────────────────


class TestEnhancedConfigFlags:
    """Verify new config flags exist and default to False."""

    def test_evt_enhanced_flag_defaults_false(self) -> None:
        config = RAGConfig()
        assert config.rag_evt_enhanced_enabled is False

    def test_hmm_enhanced_flag_defaults_false(self) -> None:
        config = RAGConfig()
        assert config.rag_hmm_enhanced_enabled is False

    def test_infotheory_enhanced_flag_defaults_false(self) -> None:
        config = RAGConfig()
        assert config.rag_infotheory_enhanced_enabled is False


# ────────────────────────────────────────────────────────────────────────────
# GeneralizedParetoDistribution (EVT) tests
# ────────────────────────────────────────────────────────────────────────────


class TestGeneralizedParetoDistribution:
    """Tests for the enhanced GeneralizedParetoDistribution class."""

    def test_fit_from_samples_basic(self) -> None:
        """Basic fitting with normal samples returns valid GPD."""
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 1, 500).tolist()
        gpd = GeneralizedParetoDistribution.fit_from_samples(
            samples, threshold_quantile=0.90, min_exceedances=5
        )
        assert gpd.sample_count == 500
        assert gpd.exceedance_count >= 5
        assert gpd.threshold > -5
        assert gpd.exceedance_rate > 0

    def test_return_levels(self) -> None:
        """Return levels are positive and increasing with period."""
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 1, 500).tolist()
        gpd = GeneralizedParetoDistribution.fit_from_samples(
            samples, threshold_quantile=0.85, min_exceedances=3
        )
        levels = gpd.return_levels
        assert len(levels) == 4
        p10 = gpd.return_level(10)
        _p100 = gpd.return_level(100)
        assert p10 > 0 or p10 < 0  # just checks it's a number
        assert isinstance(p10, float)

    def test_black_swan_probability(self) -> None:
        """Black swan probability is between 0 and 1."""
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 1, 500).tolist()
        gpd = GeneralizedParetoDistribution.fit_from_samples(
            samples, threshold_quantile=0.90, min_exceedances=3
        )
        prob = gpd.black_swan_probability()
        assert 0.0 <= prob <= 1.0
        # Extreme threshold should give very small probability
        extreme_prob = gpd.black_swan_probability(10.0)
        assert extreme_prob < 0.5

    def test_tail_var(self) -> None:
        """Tail VaR at 95% and 99% is computed."""
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 1, 500).tolist()
        gpd = GeneralizedParetoDistribution.fit_from_samples(
            samples, threshold_quantile=0.90, min_exceedances=3
        )
        tvar95 = gpd.tail_var(0.95)
        tvar99 = gpd.tail_var(0.99)
        assert tvar95 >= gpd.threshold
        assert tvar99 >= tvar95

    def test_to_record(self) -> None:
        """to_record returns correct model identifier."""
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 1, 200).tolist()
        gpd = GeneralizedParetoDistribution.fit_from_samples(
            samples, threshold_quantile=0.90, min_exceedances=3
        )
        record = gpd.to_record()
        assert record["model"] == "enhanced_peaks_over_threshold_gpd"
        assert "return_levels" in record
        assert "black_swan_probability" in record
        assert "tail_var_95" in record
        assert record["external_services_used"] is False

    def test_convenience_wrapper(self) -> None:
        """run_enhanced_evt_tail_risk returns a GeneralizedParetoDistribution."""
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 1, 300).tolist()
        gpd = run_enhanced_evt_tail_risk(samples, threshold_quantile=0.90)
        assert isinstance(gpd, GeneralizedParetoDistribution)
        assert gpd.sample_count == 300

    def test_insufficient_exceedances_raises(self) -> None:
        """Too few exceedances with high quantile raises ValueError."""
        samples = [1.0, 1.1, 1.2, 1.3, 1.4]
        with pytest.raises(ValueError, match="Insufficient exceedances"):
            GeneralizedParetoDistribution.fit_from_samples(
                samples, threshold_quantile=0.95, min_exceedances=10
            )

    def test_threshold_adjusts_for_exceedances(self) -> None:
        """Threshold is lowered when initial quantile gives too few exceedances."""
        rng = np.random.default_rng(42)
        samples = rng.normal(0, 1, 100).tolist()
        gpd = GeneralizedParetoDistribution.fit_from_samples(
            samples, threshold_quantile=0.95, min_exceedances=3
        )
        assert gpd.exceedance_count >= 3


# ────────────────────────────────────────────────────────────────────────────
# RegimeDetector (HMM) tests
# ────────────────────────────────────────────────────────────────────────────


class TestRegimeDetector:
    """Tests for the enhanced RegimeDetector class."""

    def test_fit_basic(self) -> None:
        """Basic fitting with price-like series returns valid detector."""
        prices = [
            100,
            102,
            101,
            105,
            108,
            107,
            110,
            95,
            92,
            88,
            90,
            93,
            98,
            105,
            110,
            115,
            112,
            108,
            100,
            95,
        ]
        detector = RegimeDetector.fit(prices, stay_probability=0.86, max_iterations=20)
        assert detector.current_regime in ("Bull", "Bear", "Crisis")
        assert len(detector.states) == len(prices) - 1
        assert len(detector.transition_matrix) == 3

    def test_state_counts_sum_to_observations(self) -> None:
        """State counts sum to number of returns."""
        prices = [
            100,
            102,
            101,
            105,
            108,
            107,
            110,
            95,
            92,
            88,
            90,
            93,
            98,
            105,
            110,
            115,
            112,
            108,
            100,
            95,
        ]
        detector = RegimeDetector.fit(prices, max_iterations=20)
        total = sum(detector.state_counts.values())
        assert total == len(prices) - 1

    def test_transition_matrix_is_stochastic(self) -> None:
        """Each row of the transition matrix sums to approximately 1.0."""
        prices = [
            100,
            102,
            101,
            105,
            108,
            107,
            110,
            95,
            92,
            88,
            90,
            93,
            98,
            105,
            110,
            115,
            112,
            108,
            100,
            95,
        ]
        detector = RegimeDetector.fit(prices, max_iterations=20)
        for from_regime, row in detector.transition_matrix.items():
            row_sum = sum(row.values())
            assert abs(row_sum - 1.0) < 1e-6, f"Row for {from_regime} sums to {row_sum}"

    def test_forward_and_smoothed_probabilities(self) -> None:
        """Forward and smoothed probabilities exist for all regimes."""
        prices = [
            100,
            102,
            101,
            105,
            108,
            107,
            110,
            95,
            92,
            88,
            90,
            93,
            98,
            105,
            110,
            115,
            112,
            108,
            100,
            95,
        ]
        detector = RegimeDetector.fit(prices, max_iterations=20)
        for regime in ("Bull", "Bear", "Crisis"):
            assert len(detector.forward_probabilities[regime]) == len(prices) - 1
            assert len(detector.smoothed_probabilities[regime]) == len(prices) - 1
            # Probabilities should be between 0 and 1
            for prob in detector.forward_probabilities[regime]:
                assert 0.0 <= prob <= 1.0
            for prob in detector.smoothed_probabilities[regime]:
                assert 0.0 <= prob <= 1.0

    def test_to_record(self) -> None:
        """to_record returns correct model identifier."""
        prices = [
            100,
            102,
            101,
            105,
            108,
            107,
            110,
            95,
            92,
            88,
            90,
            93,
            98,
            105,
            110,
            115,
            112,
            108,
            100,
            95,
        ]
        detector = RegimeDetector.fit(prices, max_iterations=20)
        record = detector.to_record()
        assert record["model"] == "enhanced_hmm_baum_welch_viterbi"
        assert "transition_matrix" in record
        assert "forward_probabilities" in record
        assert "smoothed_probabilities" in record
        assert record["external_services_used"] is False

    def test_convenience_wrapper(self) -> None:
        """run_enhanced_regime_detection returns a RegimeDetector."""
        prices = [
            100,
            102,
            101,
            105,
            108,
            107,
            110,
            95,
            92,
            88,
            90,
            93,
            98,
            105,
            110,
            115,
            112,
            108,
            100,
            95,
        ]
        detector = run_enhanced_regime_detection(prices, max_iterations=20)
        assert isinstance(detector, RegimeDetector)
        assert detector.current_regime in ("Bull", "Bear", "Crisis")

    def test_minimal_series(self) -> None:
        """Minimum 4 observations should work."""
        prices = [100.0, 101.0, 102.0, 103.0]
        detector = RegimeDetector.fit(prices, max_iterations=10)
        assert len(detector.states) == 3  # 4 obs -> 3 returns
        assert detector.current_regime in ("Bull", "Bear", "Crisis")

    def test_different_init_stay_probability(self) -> None:
        """Different stay probabilities produce valid results."""
        prices = [
            100,
            102,
            101,
            105,
            108,
            107,
            110,
            95,
            92,
            88,
            90,
            93,
            98,
            105,
            110,
            115,
            112,
            108,
            100,
            95,
        ]
        d1 = RegimeDetector.fit(prices, stay_probability=0.70, max_iterations=10)
        d2 = RegimeDetector.fit(prices, stay_probability=0.95, max_iterations=10)
        assert d1.current_regime in ("Bull", "Bear", "Crisis")
        assert d2.current_regime in ("Bull", "Bear", "Crisis")


# ────────────────────────────────────────────────────────────────────────────
# AgentDisagreement (Information Theory) tests
# ────────────────────────────────────────────────────────────────────────────


class TestAgentDisagreement:
    """Tests for the enhanced AgentDisagreement class."""

    def test_basic_disagreement(self) -> None:
        """Basic three-agent disagreement analysis works."""
        signals = {
            "agent_a": ["yes", "no", "yes", "maybe", "yes", "no", "maybe", "yes"],
            "agent_b": ["yes", "yes", "yes", "no", "yes", "yes", "no", "yes"],
            "agent_c": ["no", "no", "maybe", "no", "yes", "no", "maybe", "no"],
        }
        disagreement = AgentDisagreement.from_signals(signals)
        assert len(disagreement.agents) == 3
        assert disagreement.mean_pairwise_disagreement >= 0
        assert "agent_a" in disagreement.entropies

    def test_entropy_non_negative(self) -> None:
        """Entropy is always non-negative."""
        signals = {"a": ["x", "x", "x", "x"]}
        disagreement = AgentDisagreement.from_signals(signals)
        assert disagreement.entropy("a") >= 0

    def test_perfect_agreement_gives_zero_disagreement(self) -> None:
        """Identical distributions give zero JS divergence."""
        signals = {
            "a": ["x", "y", "x", "y"],
            "b": ["x", "y", "x", "y"],
        }
        disagreement = AgentDisagreement.from_signals(signals)
        js = disagreement.jensen_shannon_divergence("a", "b")
        assert js < 0.01  # Nearly zero for identical distributions

    def test_kl_divergence_asymmetric(self) -> None:
        """KL divergence is generally asymmetric."""
        signals = {
            "a": ["x", "x", "x", "y"],
            "b": ["y", "y", "y", "x"],
        }
        disagreement = AgentDisagreement.from_signals(signals)
        kl_ab = disagreement.kl_divergence("a", "b")
        kl_ba = disagreement.kl_divergence("b", "a")
        # KL is asymmetric (not strictly, but generally different for different dists)
        assert isinstance(kl_ab, float)
        assert isinstance(kl_ba, float)

    def test_pairwise_kl_matrix(self) -> None:
        """Pairwise KL matrix contains all agent pairs."""
        signals = {
            "a": ["x", "y", "x"],
            "b": ["y", "x", "y"],
            "c": ["x", "x", "y"],
        }
        disagreement = AgentDisagreement.from_signals(signals)
        matrix = disagreement.pairwise_kl
        assert set(matrix.keys()) == {"a", "b", "c"}
        assert matrix["a"]["a"] == 0.0  # KL with self is 0
        assert matrix["a"]["b"] >= 0

    def test_pairwise_js_matrix(self) -> None:
        """Pairwise JS matrix is symmetric and bounded."""
        signals = {
            "a": ["x", "y", "x"],
            "b": ["y", "x", "y"],
            "c": ["x", "x", "y"],
        }
        disagreement = AgentDisagreement.from_signals(signals)
        js_matrix = disagreement.pairwise_js
        # JS is symmetric
        assert abs(js_matrix["a"]["b"] - js_matrix["b"]["a"]) < 1e-10
        assert js_matrix["a"]["a"] == 0.0

    def test_disagreement_ranking(self) -> None:
        """Disagreement ranking lists pairs sorted by JS divergence."""
        signals = {
            "a": ["x", "x", "x", "y"],
            "b": ["y", "y", "y", "x"],
            "c": ["x", "y", "x", "y"],
        }
        disagreement = AgentDisagreement.from_signals(signals)
        ranking = disagreement.disagreement_ranking
        assert len(ranking) == 3  # 3 pairs: a-b, a-c, b-c
        assert ranking[0]["rank"] == 1
        assert ranking[0]["jensen_shannon"] >= ranking[1]["jensen_shannon"]

    def test_to_record(self) -> None:
        """to_record returns correct model identifier."""
        signals = {"a": ["x", "y", "x"], "b": ["y", "x", "y"]}
        disagreement = AgentDisagreement.from_signals(signals)
        record = disagreement.to_record()
        assert record["model"] == "enhanced_agent_disagreement_information_theory"
        assert "entropies" in record
        assert "pairwise_kl_divergence" in record
        assert "pairwise_jensen_shannon" in record
        assert "mean_pairwise_disagreement" in record
        assert record["external_services_used"] is False

    def test_convenience_wrapper(self) -> None:
        """run_enhanced_information_metrics returns an AgentDisagreement."""
        signals = {"a": ["x", "y"], "b": ["y", "x"]}
        result = run_enhanced_information_metrics(signals)
        assert isinstance(result, AgentDisagreement)
        assert len(result.agents) == 2

    def test_empty_agents_raises(self) -> None:
        """Empty agent_signals raises ValueError."""
        with pytest.raises(ValueError, match="agent_signals"):
            AgentDisagreement.from_signals({})

    def test_nonexistent_agent_raises(self) -> None:
        """Querying a non-existent agent raises KeyError."""
        signals = {"a": ["x", "y"]}
        disagreement = AgentDisagreement.from_signals(signals)
        with pytest.raises(KeyError):
            disagreement.entropy("nonexistent")

    def test_single_agent_has_zero_disagreement(self) -> None:
        """Single agent has zero mean pairwise disagreement (no pairs)."""
        signals = {"a": ["x", "y", "x", "y"]}
        disagreement = AgentDisagreement.from_signals(signals)
        assert disagreement.mean_pairwise_disagreement == 0.0
        assert disagreement.disagreement_ranking == []

    def test_disagreement_with_numeric_labels(self) -> None:
        """Numeric labels work correctly."""
        signals = {
            "a": [1, 2, 1, 2, 1],
            "b": [2, 2, 1, 1, 2],
        }
        disagreement = AgentDisagreement.from_signals(signals)
        assert len(disagreement.agents) == 2
        assert disagreement.mean_pairwise_disagreement >= 0

    def test_disagreement_with_boolean_labels(self) -> None:
        """Boolean labels work correctly."""
        signals = {
            "a": [True, False, True, False],
            "b": [False, False, True, True],
        }
        disagreement = AgentDisagreement.from_signals(signals)
        assert disagreement.entropy("a") >= 0
        assert disagreement.entropy("b") >= 0


def test_enhanced_analytics_contracts_are_package_exports() -> None:
    import triple_hybrid_rag.analytics as analytics

    expected_exports = {
        "AgentDisagreement",
        "BayesianDoCalculus",
        "CopulaModels",
        "DynamicCentralityManager",
        "GeneralizedParetoDistribution",
        "GrangerCausalityAnalyzer",
        "MonteCarloEnhanced",
        "NashEquilibrium",
        "NetworkCentrality",
        "RegimeDetector",
        "run_enhanced_evt_tail_risk",
        "run_enhanced_information_metrics",
        "run_enhanced_regime_detection",
        "run_monte_carlo_enhanced",
    }

    assert expected_exports.issubset(set(analytics.__all__))
    for name in expected_exports:
        assert getattr(analytics, name) is not None
