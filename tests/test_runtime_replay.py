from __future__ import annotations

import json
from pathlib import Path

import pytest

from voice_agent.runtime_experiments.latency_corpus import load_latency_corpus
from voice_agent.runtime_experiments.replay import ReplayError, load_corpus, replay

CASES = Path(__file__).parent / "fixtures/voice_runtime_mvp/cases.json"
LATENCY_CASES = Path(__file__).parent / "fixtures/voice_runtime_mvp/latency_cases.json"


def test_fixture_schedule_and_partition_are_reproducible() -> None:
    # Given: the frozen, synthetic corpus with independently named partition stimuli.
    corpus = load_corpus(CASES)

    # When: all four schedules per family drive the actual turn and playback reducers twice.
    first = tuple(replay(case, variant) for case in corpus.scenarios
                  for variant in ("positive", "contrast"))
    second = tuple(replay(case, variant) for case in corpus.scenarios
                   for variant in ("positive", "contrast"))

    # Then: observable state transitions, identities, and schedule digests remain stable.
    assert first == second
    assert len(first) == 64
    assert all(result.actions and result.schedule_sha256 and
               result.boundary == "behavioral-composed-fake-boundaries" for result in first)
    assert any("invalidated" in result.actions for result in first)
    assert any("expired_mark" in result.actions for result in first)
    assert first[0].accepted_text == "Leia o bloco C"
    assert first[1].accepted_text == "Leia o"
    assert first[36].transport_confirmed
    assert not first[37].transport_confirmed


def test_out_of_order_missing_and_leaked_holdout_inputs_fail(tmp_path: Path) -> None:
    # Given: each corruption is applied to a disposable copy of the frozen source.
    raw = CASES.read_text(encoding="utf-8")
    broken = (
        raw.replace('"at_ms":1580,"after":["part_a","stop"]',
                    '"at_ms":1200,"after":["part_a","stop"]', 1),
        raw.replace('"expected":"segment_accepted"', '"expected":""', 1),
        json.dumps({**json.loads(raw), "scenarios": []}),
        json.dumps({**json.loads(raw), "contracts": {}}),
        raw.replace("synthetic-read-block-c-split-b-independent",
                    "synthetic-read-block-c-split-a", 1),
        raw.replace('"after":["media"]', '"after":[]', 1),
    )

    # When/Then: no malformed schedule, missing assertion or leaked input is replayable.
    for index, content in enumerate(broken):
        path = tmp_path / f"corrupt-{index}.json"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ReplayError):
            load_corpus(path)


def test_expected_action_mismatch_fails_instead_of_rendering_a_log(tmp_path: Path) -> None:
    # Given: an intact schedule with an incorrect outcome assertion.
    path = tmp_path / "wrong-outcome.json"
    path.write_text(CASES.read_text(encoding="utf-8").replace(
        '"expected":"voice_started"', '"expected":"turn_committed"', 1,
    ), encoding="utf-8")

    # When/Then: the real reducer result is compared, not merely displayed.
    case = load_corpus(path).scenarios[0]
    with pytest.raises(ReplayError, match="expected turn_committed, got voice_started"):
        replay(case, "positive")


def test_detached_event_before_termination_is_rejected() -> None:
    case = load_corpus(CASES).scenarios[0]
    orphan = case.positive[1].model_copy(update={"id": "orphan", "at_ms": 1570,
                                          "after": ("start",)})
    schedule = (*case.positive[:-1], orphan, case.positive[-1])

    with pytest.raises(ReplayError, match="causal"):
        replay(case.model_copy(update={"positive": schedule}), "positive")


def test_clear_ack_race_changes_evidence_when_schedule_is_perturbed() -> None:
    case = next(item for item in load_corpus(CASES).scenarios if item.id == "I12-calibration")
    cleared_first = replay(case, "contrast")
    steps = case.contrast
    acknowledged = steps[4].model_copy(update={"at_ms": 1510, "after": ("mark",),
                                               "expected": "acknowledged"})
    cleared = steps[3].model_copy(update={"at_ms": 1520, "after": ("mark", "ack")})
    end = steps[-1].model_copy(update={"after": ("start", "clear")})
    reordered = (*steps[:3], acknowledged, cleared, end)

    acknowledged_first = replay(case.model_copy(update={"contrast": reordered}), "contrast")

    assert not cleared_first.transport_confirmed
    assert cleared_first.actions[-2] == "invalidated"
    assert acknowledged_first.transport_confirmed
    assert acknowledged_first.actions[-3] == "acknowledged"


def test_latency_primary_inputs_are_frozen_and_distinct(tmp_path: Path) -> None:
    corpus = load_latency_corpus(LATENCY_CASES)

    assert tuple(case.id for case in corpus.cases) == ("P01", "P02", "P03", "P04")
    assert len({case.stimulus for case in corpus.cases}) == 4
    assert all(case.input_end_ms == 1000 and case.anchor_origin == "fixture"
               for case in corpus.cases)
    assert all(tuple(event.at_ms for event in case.schedule) == (1300, 1360, 1500, 1550)
               for case in corpus.cases)

    raw = LATENCY_CASES.read_text(encoding="utf-8")
    for index, content in enumerate((
        json.dumps({**json.loads(raw), "cases": []}),
        raw.replace("Recife", "+55 11 99999-9999", 1),
    )):
        path = tmp_path / f"latency-invalid-{index}.json"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ReplayError):
            load_latency_corpus(path)
