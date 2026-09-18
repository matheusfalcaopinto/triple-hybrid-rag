# pyright: reportMissingImports=false

from __future__ import annotations

import json
import sys

import pytest

from triple_hybrid_rag.agents.bias_system import (
    CONTRARIAN_AGENT_ID,
    MAX_CORRECTION,
    BiasTracker,
    BrierScorer,
    ContrarianAgent,
    PredictionRecord,
)
from triple_hybrid_rag.cli import main


def test_empty_history_returns_neutral_brier_score() -> None:
    result = BrierScorer().score(())

    assert result.brier_score == pytest.approx(0.25)
    assert result.prediction_count == 0
    assert result.correction == pytest.approx(0.0)
    assert result.multiplier == pytest.approx(1.0)


def test_perfect_predictions_receive_positive_bounded_correction() -> None:
    records = (
        PredictionRecord(agent_id="analyst", predicted_probability=1.0, outcome=True),
        PredictionRecord(agent_id="analyst", predicted_probability=0.0, outcome=False),
    )

    result = BrierScorer().score(records)

    assert result.brier_score == pytest.approx(0.0)
    assert result.correction == pytest.approx(MAX_CORRECTION)
    assert result.multiplier == pytest.approx(1.2)


def test_poor_predictions_receive_negative_bounded_correction() -> None:
    records = (
        PredictionRecord(agent_id="analyst", predicted_probability=0.0, outcome=True),
        PredictionRecord(agent_id="analyst", predicted_probability=1.0, outcome=False),
    )

    result = BrierScorer().score(records)

    assert result.brier_score == pytest.approx(1.0)
    assert result.correction == pytest.approx(-MAX_CORRECTION)
    assert result.multiplier == pytest.approx(0.8)


def test_bias_tracker_applies_two_layer_hierarchical_weights() -> None:
    tracker = BiasTracker(agent_weights={"analyst": 1.5})
    tracker.set_dimension_weight("analyst", "evidence", 0.5)

    assert tracker.weights_for("analyst").agent_weight == pytest.approx(1.5)
    assert tracker.weights_for("analyst").dimension_weights == {"evidence": 0.5}
    assert tracker.effective_weight("analyst", "evidence") == pytest.approx(0.75)
    assert tracker.effective_weight("analyst", "missing") == pytest.approx(1.5)


def test_brier_corrections_are_bounded_for_agent_and_dimension_layers() -> None:
    tracker = BiasTracker(agent_weights={"analyst": 1.0})
    records = (
        PredictionRecord(
            agent_id="analyst",
            dimension="evidence",
            predicted_probability=1.0,
            outcome=True,
        ),
        PredictionRecord(
            agent_id="analyst",
            dimension="evidence",
            predicted_probability=0.0,
            outcome=False,
        ),
    )

    weights = tracker.apply_brier_corrections(records)["analyst"]

    assert weights.agent_weight == pytest.approx(1.2)
    assert weights.dimension_weights["evidence"] == pytest.approx(1.2)
    assert tracker.effective_weight("analyst", "evidence") == pytest.approx(1.44)


def test_contrarian_agent_is_locked_to_one_and_always_shown() -> None:
    tracker = BiasTracker(agent_weights={CONTRARIAN_AGENT_ID: 0.1})
    tracker.set_dimension_weight(CONTRARIAN_AGENT_ID, "evidence", 0.1)
    tracker.apply_brier_corrections(
        (
            PredictionRecord(
                agent_id=CONTRARIAN_AGENT_ID,
                dimension="evidence",
                predicted_probability=0.0,
                outcome=True,
            ),
        )
    )

    weights = tracker.weights_for(CONTRARIAN_AGENT_ID)
    report = tracker.report(CONTRARIAN_AGENT_ID, show=False)

    assert weights.agent_weight == pytest.approx(1.0)
    assert weights.dimension_weights == {}
    assert weights.locked is True
    assert tracker.effective_weight(CONTRARIAN_AGENT_ID, "evidence") == pytest.approx(1.0)
    assert report.shown is True
    assert report.contrarian is True


def test_display_reports_include_contrarian_by_default() -> None:
    reports = BiasTracker().display_reports(("analyst",))

    assert [report.agent_id for report in reports] == ["analyst", CONTRARIAN_AGENT_ID]
    assert reports[1].shown is True


def test_monthly_evolution_report_is_deterministic() -> None:
    tracker = BiasTracker(agent_weights={"analyst": 1.0})
    records = (
        PredictionRecord(
            agent_id="analyst",
            predicted_probability=1.0,
            outcome=True,
            timestamp="2026-02-03T00:00:00Z",
        ),
        PredictionRecord(
            agent_id="analyst",
            predicted_probability=0.0,
            outcome=False,
            timestamp="2026-01-03T00:00:00Z",
        ),
        PredictionRecord(
            agent_id="other",
            predicted_probability=0.0,
            outcome=True,
            timestamp="2025-12-03T00:00:00Z",
        ),
    )

    report = tracker.report("analyst", records)

    assert [point.month for point in report.monthly_evolution] == ["2026-01", "2026-02"]
    assert [point.prediction_count for point in report.monthly_evolution] == [1, 1]
    assert [point.effective_weight for point in report.monthly_evolution] == pytest.approx(
        [1.2, 1.44]
    )


def test_contrarian_challenge_is_deterministic() -> None:
    challenge = ContrarianAgent(weight=0.1).challenge(
        "ship the plan", context="rollback is unclear"
    )

    assert "Contrarian challenge" in challenge
    assert "ship the plan" in challenge
    assert "rollback is unclear" in challenge


def test_agent_report_cli_outputs_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["thr", "agent-report", CONTRARIAN_AGENT_ID, "--json"])

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "agent-report"
    assert payload["status"] == "pass"
    assert payload["agent_id"] == CONTRARIAN_AGENT_ID
    assert payload["shown"] is True
    assert payload["contrarian"] is True
    assert payload["weights"]["agent_weight"] == 1.0
