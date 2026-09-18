"""Tests for enhanced analytics modules: Granger causality, copula models,
game theory Nash equilibrium, and network centrality with SIR contagion."""

from __future__ import annotations

import numpy as np

from triple_hybrid_rag.analytics.copula import CopulaModels
from triple_hybrid_rag.analytics.game_theory import NashEquilibrium
from triple_hybrid_rag.analytics.network_analytics import (
    NetworkCentrality,
    NetworkGraph,
    SIRSimulationConfig,
)
from triple_hybrid_rag.analytics.time_series import GrangerCausalityAnalyzer

# ────────────────────────────────────────────────────────────────────────────
# GrangerCausalityAnalyzer tests
# ────────────────────────────────────────────────────────────────────────────


class TestGrangerCausalityAnalyzer:
    """Tests for the enhanced GrangerCausalityAnalyzer class."""

    def test_disabled_returns_degraded(self) -> None:
        """When enabled=False, analyze() returns degraded response."""
        series = {"x": [1.0, 2.0, 3.0, 4.0, 5.0], "y": [2.0, 4.0, 6.0, 8.0, 10.0]}
        analyzer = GrangerCausalityAnalyzer(series, enabled=False)
        result = analyzer.analyze()
        assert result["status"] == "degraded"
        assert result["empty"] is True

    def test_enabled_runs_analysis(self) -> None:
        """When enabled=True, analyze() returns granger results with validated edges."""
        n = 50
        rng = np.random.default_rng(42)
        x_arr = np.cumsum(rng.normal(0, 1, n))
        y_arr = np.cumsum(rng.normal(0, 1, n))
        series = {"x": x_arr.tolist(), "y": y_arr.tolist()}
        analyzer = GrangerCausalityAnalyzer(series, lag_order=1, p_threshold=0.5, enabled=True)
        result = analyzer.analyze()
        assert result["engine"] == "granger_causality_enhanced"
        assert "granger_results" in result
        assert "validated_edges" in result
        assert result["total_pairs_tested"] == 2  # x->y, y->x

    def test_single_variable_returns_degraded(self) -> None:
        """Single-variable series returns degraded."""
        series = {"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
        analyzer = GrangerCausalityAnalyzer(series, enabled=True)
        result = analyzer.analyze()
        assert result["status"] == "degraded"

    def test_validate_temporal_edges(self) -> None:
        """validate_temporal_edges returns validated and pruned edges."""
        n = 30
        rng = np.random.default_rng(99)
        x_arr = np.cumsum(rng.normal(0, 1, n))
        y_arr = x_arr + rng.normal(0, 0.5, n)  # y depends on x
        series = {"x": x_arr.tolist(), "y": y_arr.tolist()}
        analyzer = GrangerCausalityAnalyzer(series, lag_order=2, p_threshold=0.9, enabled=True)
        result = analyzer.validate_temporal_edges()
        assert "validated_edges" in result
        assert "pruned_edges" in result
        assert isinstance(result["validated_edges"], list)
        assert isinstance(result["pruned_edges"], list)

    def test_disabled_validate_returns_degraded(self) -> None:
        """Disabled analyzer returns degraded for validate_temporal_edges."""
        series = {"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]}
        analyzer = GrangerCausalityAnalyzer(series, enabled=False)
        result = analyzer.validate_temporal_edges()
        assert result["status"] == "degraded"


# ────────────────────────────────────────────────────────────────────────────
# CopulaModels tests
# ────────────────────────────────────────────────────────────────────────────


class TestCopulaModels:
    """Tests for the enhanced CopulaModels class."""

    def test_disabled_returns_degraded(self) -> None:
        """When enabled=False, all methods return degraded."""
        left = [0.1, 0.3, 0.5, 0.7, 0.9]
        right = [0.2, 0.4, 0.6, 0.8, 1.0]
        models = CopulaModels(left, right, enabled=False)
        assert models.fit_clayton()["status"] == "degraded"
        assert models.fit_gumbel()["status"] == "degraded"
        assert models.fit_student_t()["status"] == "degraded"
        assert models.joint_tail_probability()["status"] == "degraded"
        assert models.time_varying_dependence()["status"] == "degraded"

    def test_fit_clayton_enabled(self) -> None:
        """Clayton copula fit returns valid analysis record."""
        rng = np.random.default_rng(7)
        x = rng.normal(0, 1, 50).tolist()
        y = 0.8 * np.array(x) + np.array(rng.normal(0, 0.5, 50)).tolist()
        models = CopulaModels(x, y, enabled=True)
        result = models.fit_clayton(tail="lower")
        assert result["family"] == "clayton"
        assert "joint_tail_probability" in result
        assert isinstance(result["joint_tail_probability"], float)

    def test_fit_gumbel_enabled(self) -> None:
        """Gumbel copula fit returns valid analysis record."""
        rng = np.random.default_rng(13)
        x = rng.normal(0, 1, 50).tolist()
        y = 0.7 * np.array(x) + np.array(rng.normal(0, 0.6, 50)).tolist()
        models = CopulaModels(x, y, enabled=True)
        result = models.fit_gumbel(tail="upper")
        assert result["family"] == "gumbel"
        assert "joint_tail_probability" in result

    def test_fit_student_t_enabled(self) -> None:
        """Student-t copula fit returns valid analysis record."""
        import pytest

        pytest.importorskip("scipy.stats")
        rng = np.random.default_rng(23)
        x = rng.normal(0, 1, 50).tolist()
        y = 0.9 * np.array(x) + np.array(rng.normal(0, 0.3, 50)).tolist()
        models = CopulaModels(x, y, enabled=True)
        result = models.fit_student_t(tail="upper")
        assert result["family"] == "student_t"
        assert "degrees_of_freedom" in result or "fit" in result

    def test_joint_tail_probability(self) -> None:
        """joint_tail_probability returns compact tail dependence summary."""
        rng = np.random.default_rng(31)
        x = rng.normal(0, 1, 40).tolist()
        y = 0.85 * np.array(x) + np.array(rng.normal(0, 0.4, 40)).tolist()
        models = CopulaModels(x, y, enabled=True)
        result = models.joint_tail_probability(family="clayton", tail="lower", quantile=0.9)
        assert result["family"] == "clayton"
        assert "model_probability" in result
        assert "empirical_probability" in result
        assert 0.0 <= result["model_probability"] <= 1.0

    def test_time_varying_dependence(self) -> None:
        """time_varying_dependence returns rolling window records."""
        x = list(range(20))
        y = [v * 2.0 + (i % 3) for i, v in enumerate(x)]
        models = CopulaModels(x, y, enabled=True)
        result = models.time_varying_dependence(window=5)
        assert result["model"] == "time_varying_dependence"
        assert "rolling_dependence" in result
        assert "global_kendall_tau" in result


# ────────────────────────────────────────────────────────────────────────────
# NashEquilibrium tests
# ────────────────────────────────────────────────────────────────────────────


class TestNashEquilibrium:
    """Tests for the enhanced NashEquilibrium class."""

    def test_disabled_returns_degraded(self) -> None:
        """When enabled=False, compute_mixed_equilibria returns degraded."""
        row = [[1.0, 0.0], [0.0, 1.0]]
        col = [[1.0, 0.0], [0.0, 1.0]]
        ne = NashEquilibrium(row, col, enabled=False)
        assert ne.compute_mixed_equilibria()["status"] == "degraded"
        assert ne.pure_equilibria()["status"] == "degraded"

    def test_pure_equilibria_coordination_game(self) -> None:
        """Coordination game has two pure Nash equilibria: (0,0) and (1,1)."""
        row = [[2.0, 0.0], [0.0, 1.0]]
        col = [[2.0, 0.0], [0.0, 1.0]]
        ne = NashEquilibrium(row, col, enabled=True)
        result = ne.pure_equilibria()
        assert result["model"] == "pure_nash_equilibria"
        assert result["pure_equilibria_count"] == 2
        actions = {(e["row_action"], e["col_action"]) for e in result["pure_equilibria"]}
        assert (0, 0) in actions
        assert (1, 1) in actions

    def test_mixed_equilibria_prisoners_dilemma(self) -> None:
        """Prisoner's dilemma has a unique (pure) Nash equilibrium."""
        row = [[-1.0, -3.0], [0.0, -2.0]]
        col = [[-1.0, 0.0], [-3.0, -2.0]]
        ne = NashEquilibrium(row, col, enabled=True)
        result = ne.compute_mixed_equilibria()
        assert result["equilibrium_count"] >= 1

    def test_best_response_analysis(self) -> None:
        """best_response_analysis returns valid best-response mapping."""
        row = [[3.0, 0.0], [5.0, 1.0]]
        col = [[3.0, 5.0], [0.0, 1.0]]
        ne = NashEquilibrium(row, col, enabled=True)
        result = ne.best_response_analysis()
        assert result["model"] == "best_response_analysis"
        assert "row_best_responses" in result
        assert "col_best_responses" in result

    def test_to_record_enabled(self) -> None:
        """to_record returns combined equilibria and pure equilibria analysis."""
        row = [[2.0, 0.0], [0.0, 2.0]]
        col = [[2.0, 0.0], [0.0, 2.0]]
        ne = NashEquilibrium(row, col, enabled=True)
        record = ne.to_record()
        assert "equilibria" in record
        assert "pure_equilibria_analysis" in record

    def test_single_action_game(self) -> None:
        """Single-action game (1x1) has one trivial equilibrium."""
        row = [[5.0]]
        col = [[3.0]]
        ne = NashEquilibrium(row, col, enabled=True)
        result = ne.compute_mixed_equilibria()
        assert result["equilibrium_count"] == 1


# ────────────────────────────────────────────────────────────────────────────
# NetworkCentrality tests
# ────────────────────────────────────────────────────────────────────────────


class TestNetworkCentrality:
    """Tests for the enhanced NetworkCentrality class."""

    def _simple_graph(self) -> NetworkGraph:
        return NetworkGraph(
            nodes=("A", "B", "C", "D"),
            edges=(("A", "B"), ("B", "C"), ("C", "D"), ("A", "C")),
            directed=True,
        )

    def test_disabled_returns_degraded(self) -> None:
        """When enabled=False, all methods return degraded/empty."""
        graph = self._simple_graph()
        nc = NetworkCentrality(graph, enabled=False)
        assert nc.betweenness() == {}
        assert nc.eigenvector() == {}
        assert nc.pagerank() == {}
        assert nc.sir_contagion()["status"] == "degraded"
        assert nc.compute_all_centrality()["status"] == "degraded"
        assert nc.run_full_analysis()["status"] == "degraded"

    def test_betweenness_enabled(self) -> None:
        """betweenness returns non-zero scores for intermediate nodes."""
        nc = NetworkCentrality(self._simple_graph(), enabled=True)
        scores = nc.betweenness()
        assert len(scores) == 4
        assert all(v >= 0.0 for v in scores.values())
        # Node B and C should have non-zero betweenness
        assert scores["B"] > 0.0 or scores["C"] > 0.0

    def test_eigenvector_enabled(self) -> None:
        """eigenvector returns normalized centrality scores."""
        nc = NetworkCentrality(self._simple_graph(), enabled=True)
        scores = nc.eigenvector()
        assert len(scores) == 4
        assert abs(sum(scores.values())) > 0.0

    def test_pagerank_enabled(self) -> None:
        """pagerank returns probability distribution (sum ~= 1)."""
        nc = NetworkCentrality(self._simple_graph(), enabled=True)
        scores = nc.pagerank()
        assert len(scores) == 4
        assert 0.99 < sum(scores.values()) < 1.01

    def test_sir_contagion_enabled(self) -> None:
        """sir_contagion returns valid SIR trajectory."""
        graph = NetworkGraph(
            nodes=("S1", "S2", "S3", "S4"),
            edges=(("S1", "S2"), ("S2", "S3"), ("S3", "S4")),
            directed=True,
        )
        nc = NetworkCentrality(
            graph,
            SIRSimulationConfig(
                infection_probability=0.8,
                recovery_probability=0.3,
                initial_infected_count=1,
                max_steps=20,
                seed=42,
            ),
            enabled=True,
        )
        result = nc.sir_contagion()
        assert result["model"] == "sir"
        assert "trajectory" in result
        assert len(result["trajectory"]) >= 1

    def test_compute_all_centrality(self) -> None:
        """compute_all_centrality returns all three centrality metrics."""
        nc = NetworkCentrality(self._simple_graph(), enabled=True)
        result = nc.compute_all_centrality()
        assert "betweenness" in result
        assert "eigenvector" in result
        assert "pagerank" in result

    def test_run_full_analysis(self) -> None:
        """run_full_analysis returns combined centrality and SIR output."""
        nc = NetworkCentrality(
            self._simple_graph(),
            SIRSimulationConfig(seed=123),
            enabled=True,
        )
        result = nc.run_full_analysis()
        assert "centrality" in result
        assert "sir" in result

    def test_single_node_graph(self) -> None:
        """Single-node graph still produces valid centrality output."""
        graph = NetworkGraph(nodes=("X",), edges=(), directed=True)
        nc = NetworkCentrality(graph, enabled=True)
        scores = nc.betweenness()
        assert scores["X"] == 0.0
        pr = nc.pagerank()
        assert abs(pr["X"] - 1.0) < 0.01
