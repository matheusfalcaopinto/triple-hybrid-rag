from __future__ import annotations

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.brier_calibration import BrierCalibration


def _engine(enabled: bool = True) -> BrierCalibration:
    return BrierCalibration(
        config=RAGConfig(
            _env_file=None,
            rag_config_toml_path="/nonexistent/ignore.toml",
            rag_brier_calibration_enabled=enabled,
        )
    )


async def test_effective_config_isolated_without_global_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden():
        raise AssertionError("Tenant-configured analytics must not consult process settings")

    monkeypatch.setattr("triple_hybrid_rag.config.get_settings", forbidden)
    enabled, disabled = _engine(), _engine(False)
    assert await enabled.compute_brier_score({"agent": [0.8, 0.2]}, [1, 0]) == pytest.approx(
        {"agent": 0.04}
    )
    assert await disabled.compute_brier_score({"agent": [0.8, 0.2]}, [1, 0]) == {"agent": 0.25}
    assert (await disabled.compute_correction_multipliers({"agent": 0.0}))[
        "agent"
    ].correction_multiplier == 1.0


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), -0.1, 1.1, "invalid"])
async def test_invalid_probability_is_an_error(probability) -> None:
    with pytest.raises(ValueError):
        await _engine().compute_brier_score({"agent": [probability]}, [1])


@pytest.mark.parametrize(
    ("predictions", "outcomes"),
    [([0.5], []), ([], [1]), ([0.5], [2]), ([0.5], [float("nan")]), ([0.5], [0, 1])],
)
async def test_invalid_observations_are_an_error(predictions, outcomes) -> None:
    with pytest.raises(ValueError):
        await _engine().compute_brier_score({"agent": predictions}, outcomes)


async def test_monthly_observations_are_required_and_never_reused() -> None:
    history = {"2026-07": {"agent": [0.8]}, "2026-08": {"agent": [0.9]}}
    with pytest.raises(ValueError, match="2026-08"):
        await _engine().compute_monthly_evolution(history, monthly_outcomes={"2026-07": [1]})
    result = await _engine().compute_monthly_evolution(
        history, monthly_outcomes={"2026-07": [1], "2026-08": [1]}
    )
    assert result.trend.direction == "improving"
    assert result.latest_mean == pytest.approx(0.01)


async def test_guardrails_reject_invalid_scores_and_thresholds() -> None:
    with pytest.raises(ValueError):
        await _engine().check_guardrails({"agent": float("nan")})
    with pytest.raises(ValueError):
        await _engine().check_guardrails({"agent": 0.2}, threshold=-1)
