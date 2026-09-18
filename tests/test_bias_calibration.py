from __future__ import annotations

import pytest

from triple_hybrid_rag.agents.bias_calibration import calibrate_agent_bias
from triple_hybrid_rag.agents.bias_system import BiasTracker, PredictionRecord


def test_calibration_preserves_referenced_records_and_locked_contrarian() -> None:
    result = calibrate_agent_bias(
        agent_predictions={"analyst": [1.0, 0.0]},
        outcomes=[1, 0],
        agent_weights={"analyst": 1.5, "contrarian": 0.1},
        dimension_weights={"analyst": {"retrieval": 0.5}},
        prediction_dimensions=["retrieval", "retrieval"],
        prediction_references=["occurrence-a", "occurrence-b"],
        historical_data={"2026-01": {"analyst": [1.0]}},
        monthly_outcomes={"2026-01": [1]},
    )
    analyst, contrarian = result["reports"]
    assert analyst["weights"]["agent_weight"] == pytest.approx(1.8)
    assert analyst["weights"]["dimension_weights"]["retrieval"] == pytest.approx(0.6)
    assert analyst["monthly_evolution"][0]["effective_weight"] == pytest.approx(1.8)
    assert contrarian["weights"]["locked"] and contrarian["shown"]
    assert contrarian["weights"]["agent_weight"] == 1.0
    assert result["prediction_records"][0]["metadata"]["reference"] == "occurrence-a"
    assert result["reference_verification"] == "caller_supplied"


def test_monthly_evolution_does_not_apply_current_calibration_twice() -> None:
    tracker = BiasTracker()
    records = [PredictionRecord("analyst", 1.0, 1, timestamp="2026-01-01T00:00:00Z")]
    tracker.apply_brier_corrections(records)
    report = tracker.report("analyst", records)
    assert report.weights.agent_weight == pytest.approx(1.2)
    assert report.monthly_evolution[0].effective_weight == pytest.approx(1.2)


@pytest.mark.parametrize(
    "overrides",
    [
        {"agent_predictions": {}},
        {"outcomes": []},
        {"outcomes": [0.5]},
        {"agent_predictions": {"a": [float("nan")]}},
        {"agent_weights": {"a": float("inf")}},
        {"agent_weights": {"contrarian": float("nan")}},
        {"dimension_weights": {"a": {"general": float("nan")}}},
        {"prediction_dimensions": ["a", "b"]},
        {"prediction_references": [""]},
        {"historical_data": {"2026-99": {"a": [0.9]}}},
        {"historical_data": {"2026-01": {"a": [0.9]}}},
    ],
)
def test_invalid_calibration_inputs_are_explicit(overrides) -> None:
    with pytest.raises(ValueError):
        calibrate_agent_bias(**({"agent_predictions": {"a": [0.9]}, "outcomes": [1]} | overrides))
