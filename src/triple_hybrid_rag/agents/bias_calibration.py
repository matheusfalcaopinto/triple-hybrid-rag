"""Calibrate observed agent prediction records for analytics and agent interfaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from triple_hybrid_rag.agents.bias_system import BiasTracker, PredictionRecord

BIAS_ALGORITHM_VERSION = "bias-brier-v1"


def calibrate_agent_bias(
    *,
    agent_predictions: Mapping[str, Sequence[float]],
    outcomes: Sequence[int],
    agent_weights: Mapping[str, float] | None = None,
    dimension_weights: Mapping[str, Mapping[str, float]] | None = None,
    prediction_dimensions: Sequence[str] = (),
    prediction_references: Sequence[str] = (),
    historical_data: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    monthly_outcomes: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Return weights plus their input history without treating forecasts as facts.

    Each outcome must be observed binary data. Source references remain caller
    assertions and are explicitly labelled; this calculation does not verify
    their truth. Current predictions calibrate weights once, while monthly
    evolution starts from the supplied baseline weights.
    """

    if not agent_predictions or not outcomes:
        raise ValueError("agent predictions and observed outcomes are required")
    for label, values in (
        ("prediction_dimensions", prediction_dimensions),
        ("prediction_references", prediction_references),
    ):
        if values and (len(values) != len(outcomes) or any(not item.strip() for item in values)):
            raise ValueError(f"{label} must contain one non-empty value per outcome")
    records = _records(
        agent_predictions,
        outcomes,
        dimensions=prediction_dimensions,
        references=prediction_references,
    )
    history: list[PredictionRecord] = []
    for month, predictions in sorted((historical_data or {}).items()):
        try:
            from datetime import date

            parsed = date.fromisoformat(f"{month}-01")
        except (TypeError, ValueError) as exc:
            raise ValueError("history months must use YYYY-MM") from exc
        if parsed.strftime("%Y-%m") != month:
            raise ValueError("history months must use YYYY-MM")
        observed = (monthly_outcomes or {}).get(month)
        if not observed:
            raise ValueError(f"observed outcomes are required for month {month}")
        history.extend(_records(predictions, observed, timestamp=f"{month}-01T00:00:00Z"))
    tracker = BiasTracker(agent_weights=agent_weights, dimension_weights=dimension_weights)
    tracker.apply_brier_corrections(records)
    reports = []
    for report in tracker.display_reports(tuple(agent_predictions), records):
        payload = report.to_dict()
        payload["monthly_evolution"] = [
            item.to_dict() for item in tracker.report(report.agent_id, history).monthly_evolution
        ]
        reports.append(payload)
    return {
        "algorithm_version": BIAS_ALGORITHM_VERSION,
        "reports": reports,
        "prediction_records": [record.to_dict() for record in records],
        "historical_records": [record.to_dict() for record in history],
        "reference_verification": "caller_supplied",
    }


def _records(
    predictions: Mapping[str, Sequence[float]],
    outcomes: Sequence[int],
    *,
    dimensions: Sequence[str] = (),
    references: Sequence[str] = (),
    timestamp: str | None = None,
) -> list[PredictionRecord]:
    if any(outcome not in (0, 1) for outcome in outcomes):
        raise ValueError("observed outcomes must be binary")
    records = []
    for agent_id, values in predictions.items():
        if len(values) != len(outcomes):
            raise ValueError(f"prediction count must match outcomes for agent {agent_id}")
        for index, (probability, outcome) in enumerate(zip(values, outcomes, strict=True)):
            records.append(
                PredictionRecord(
                    agent_id=agent_id,
                    predicted_probability=probability,
                    outcome=outcome,
                    dimension=dimensions[index] if dimensions else "general",
                    timestamp=timestamp,
                    metadata={
                        "input_index": index,
                        "reference": references[index] if references else None,
                    },
                )
            )
    return records
