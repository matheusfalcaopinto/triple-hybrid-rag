from __future__ import annotations

import pytest

from triple_hybrid_rag.analytics.bayesian import (
    BayesianDoCalculus,
    BayesianNetwork,
    BayesianNode,
    ConfounderIdentificationResult,
    CounterfactualQueryResult,
    DoCalculusResult,
)


def _chain_network() -> BayesianNetwork:
    """Build a chain graph: A → B → C."""
    return BayesianNetwork(
        (
            BayesianNode("A", cpt={(): {"0": 0.6, "1": 0.4}}),
            BayesianNode(
                "B",
                parents=("A",),
                cpt={
                    ("0",): {"0": 0.7, "1": 0.3},
                    ("1",): {"0": 0.2, "1": 0.8},
                },
            ),
            BayesianNode(
                "C",
                parents=("B",),
                cpt={
                    ("0",): {"0": 0.9, "1": 0.1},
                    ("1",): {"0": 0.4, "1": 0.6},
                },
            ),
        )
    )


def _chain_network_records() -> list[dict]:
    return [node.to_record() for node in _chain_network().nodes]


def _fork_network() -> BayesianNetwork:
    """Build a fork graph: C ← A → B (common cause A for C and B)."""
    return BayesianNetwork(
        (
            BayesianNode("A", cpt={(): {"0": 0.5, "1": 0.5}}),
            BayesianNode(
                "B",
                parents=("A",),
                cpt={
                    ("0",): {"0": 0.8, "1": 0.2},
                    ("1",): {"0": 0.3, "1": 0.7},
                },
            ),
            BayesianNode(
                "C",
                parents=("A",),
                cpt={
                    ("0",): {"0": 0.9, "1": 0.1},
                    ("1",): {"0": 0.4, "1": 0.6},
                },
            ),
        )
    )


def _collider_network() -> BayesianNetwork:
    """Build a collider graph: A → B ← C (common effect B)."""
    return BayesianNetwork(
        (
            BayesianNode("A", cpt={(): {"0": 0.6, "1": 0.4}}),
            BayesianNode("C", cpt={(): {"0": 0.5, "1": 0.5}}),
            BayesianNode(
                "B",
                parents=("A", "C"),
                cpt={
                    ("0", "0"): {"0": 0.95, "1": 0.05},
                    ("0", "1"): {"0": 0.7, "1": 0.3},
                    ("1", "0"): {"0": 0.6, "1": 0.4},
                    ("1", "1"): {"0": 0.1, "1": 0.9},
                },
            ),
        )
    )


# ── Chain (A → B → C) ────────────────────────────────────────────────────────


def test_do_operator_chain_reduces_c_given_do_b_0() -> None:
    network = _chain_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.do_operator(
        intervention_variable="B", target_variable="C", intervention_state="0"
    )

    # P(C=1 | do(B=0)) should be 0.1 (direct from CPT of C given B=0)
    assert isinstance(result, DoCalculusResult)
    assert result.causal_effect["1"] == pytest.approx(0.1)
    # Observational P(C=1) without intervention should be higher (A can make B=1)
    assert result.observational_distribution["1"] > 0.1


def test_do_operator_chain_increases_c_given_do_b_1() -> None:
    network = _chain_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.do_operator(
        intervention_variable="B", target_variable="C", intervention_state="1"
    )

    assert result.causal_effect["1"] == pytest.approx(0.6)


def test_identify_confounders_chain_returns_empty_for_a_and_c() -> None:
    network = _chain_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.identify_confounders(treatment="A", outcome="C")

    assert isinstance(result, ConfounderIdentificationResult)
    assert result.confounders == []
    assert result.d_separated is False  # A→B→C path keeps them dependent


def test_compute_counterfactual_chain_what_if_b_was_0() -> None:
    network = _chain_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.compute_counterfactual(
        evidence={"A": "1"},
        intervention={"B": "0"},
        query="C",
    )

    assert isinstance(result, CounterfactualQueryResult)
    # Factual: P(C=1 | A=1) = P(C=1|B=0)*P(B=0|A=1) + P(C=1|B=1)*P(B=1|A=1)
    # = 0.1 * 0.2 + 0.6 * 0.8 = 0.02 + 0.48 = 0.5
    assert result.factual_distribution["1"] == pytest.approx(0.5)
    # Counterfactual: P(C=1 | A=1, do(B=0)) = P(C=1 | B=0) = 0.1
    # (evidence A=1 is discarded for C since only B→C matters)
    assert result.counterfactual_distribution["1"] == pytest.approx(0.1)


# ── Fork (C ← A → B) ─────────────────────────────────────────────────────────


def test_identify_confounders_fork_finds_a_as_confounder() -> None:
    network = _fork_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.identify_confounders(treatment="B", outcome="C")

    assert isinstance(result, ConfounderIdentificationResult)
    assert "A" in result.confounders
    assert len(result.backdoor_paths) > 0


def test_do_operator_fork_removes_a_influence_on_b() -> None:
    network = _fork_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.do_operator(
        intervention_variable="A", target_variable="B", intervention_state="0"
    )

    # P(B=1 | do(A=0)) = 0.2 directly from CPT
    assert result.causal_effect["1"] == pytest.approx(0.2)


def test_compute_counterfactual_fork_what_if_a_was_1() -> None:
    network = _fork_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.compute_counterfactual(
        evidence={"B": "0"},
        intervention={"A": "1"},
        query="C",
    )

    assert isinstance(result, CounterfactualQueryResult)
    # Factual: C distribution given B=0 (A influences both)
    factual_c1 = result.factual_distribution["1"]
    # Counterfactual: C given do(A=1), observing B=0
    cf_c1 = result.counterfactual_distribution["1"]
    # Values should differ because A directly influences C
    assert factual_c1 != pytest.approx(cf_c1)


# ── Collider (A → B ← C) ─────────────────────────────────────────────────────


def test_identify_confounders_collider_returns_empty() -> None:
    network = _collider_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.identify_confounders(treatment="A", outcome="C")

    assert isinstance(result, ConfounderIdentificationResult)
    assert result.confounders == []
    # A and C are marginally independent (no common cause)
    assert result.d_separated is True


def test_do_operator_collider_on_a_affects_b_only() -> None:
    network = _collider_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.do_operator(
        intervention_variable="A", target_variable="B", intervention_state="1"
    )

    assert isinstance(result, DoCalculusResult)
    # P(B=1 | do(A=1)) = P(B=1|A=1,C=0)*P(C=0) + P(B=1|A=1,C=1)*P(C=1)
    # = 0.4 * 0.5 + 0.9 * 0.5 = 0.2 + 0.45 = 0.65
    assert result.causal_effect["1"] == pytest.approx(0.65)


def test_compute_counterfactual_collider_conditioning_creates_association() -> None:
    """Conditioning on the collider B creates association between A and C.

    When we intervene on A (do(A=1)), evidence on A must be excluded.
    The counterfactual computes P(C | evidence_B, do(A=1)) vs P(C | evidence_B, A=0).
    """
    network = _collider_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.compute_counterfactual(
        evidence={"B": "1"},
        intervention={"A": "1"},
        query="C",
    )

    assert isinstance(result, CounterfactualQueryResult)
    # When B=1 is observed (collider), computing the factual (with no A evidence)
    # vs counterfactual (with do(A=1)) should differ because A influences C
    # through the conditioning on the collider B.
    assert result.factual_distribution["1"] != pytest.approx(
        result.counterfactual_distribution["1"]
    )


# ── Integration tests ─────────────────────────────────────────────────────────


def test_network_from_records_integrates_with_do_calculus() -> None:
    network = BayesianNetwork.from_records(_chain_network_records())
    do_calc = BayesianDoCalculus(network)
    result = do_calc.do_operator(
        intervention_variable="B", target_variable="C", intervention_state="1"
    )

    assert result.causal_effect["1"] == pytest.approx(0.6)


def test_do_operator_defaults_to_first_state_when_not_specified() -> None:
    network = _chain_network()
    do_calc = BayesianDoCalculus(network)
    result = do_calc.do_operator(intervention_variable="B", target_variable="C")

    # Without state, defaults to B's first state ("0")
    assert result.causal_effect["1"] == pytest.approx(0.1)


def test_bayesian_do_calculus_rejects_non_network() -> None:
    with pytest.raises(ValueError, match="BayesianNetwork"):
        BayesianDoCalculus("not_a_network")  # type: ignore[arg-type]


def test_do_operator_rejects_same_treatment_and_target() -> None:
    network = _chain_network()
    do_calc = BayesianDoCalculus(network)
    # The underlying do_operator function rejects same variable
    with pytest.raises(ValueError, match="different"):
        do_calc.do_operator(intervention_variable="A", target_variable="A")


def test_do_operator_rejects_unknown_variable() -> None:
    network = _chain_network()
    do_calc = BayesianDoCalculus(network)
    with pytest.raises(ValueError, match="Unknown"):
        do_calc.do_operator(intervention_variable="Z", target_variable="C")


def test_identify_confounders_rejects_unknown_variable() -> None:
    network = _chain_network()
    do_calc = BayesianDoCalculus(network)
    with pytest.raises(ValueError, match="Unknown"):
        do_calc.identify_confounders(treatment="Z", outcome="C")


def test_compute_counterfactual_rejects_unknown_variable() -> None:
    network = _chain_network()
    do_calc = BayesianDoCalculus(network)
    with pytest.raises(ValueError, match="Unknown"):
        do_calc.compute_counterfactual(
            evidence={"Z": "0"},
            intervention={"A": "1"},
            query="C",
        )


def test_existing_bayesian_network_unchanged_by_do_calculus() -> None:
    """BayesianDoCalculus wraps, never modifies, the underlying network."""
    network = _chain_network()
    node_names_before = list(network.variable_names)
    _do_calc = BayesianDoCalculus(network)
    node_names_after = list(network.variable_names)

    assert node_names_before == node_names_after
