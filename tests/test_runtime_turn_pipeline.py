from __future__ import annotations

from pathlib import Path

import pytest
from runtime_turn_pipeline_current_scenario import exercise_current_cycle_gate
from runtime_turn_pipeline_parity_scenario import exercise_old_cycle_fence_and_baseline_parity


@pytest.mark.asyncio
async def test_real_pipeline_uses_current_cycle_gate_and_contextual_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await exercise_current_cycle_gate(monkeypatch, tmp_path)


@pytest.mark.asyncio
async def test_baseline_parity_and_old_cycle_cannot_bypass_new_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    await exercise_old_cycle_fence_and_baseline_parity(monkeypatch, tmp_path)
