from __future__ import annotations

import copy
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from scripts import validate_feature_ledger as validator

ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = ROOT / "docs" / "FEATURE_LEDGER.md"
MATRIX_PATH = ROOT / "docs" / "RESEARCH_ADOPTION_MATRIX.md"
STATUS_SYMBOLS = {
    "DONE": "✅ DONE",
    "PARTIAL": "⚠️ PARTIAL",
    "SCAFFOLD": "🔧 SCAFFOLD",
    "GATED": "🚫 GATED",
    "ABSENT": "❌ ABSENT",
}


def _ledger_payload() -> dict[str, object]:
    text = LEDGER_PATH.read_text(encoding="utf-8")
    match = re.search(r"```yaml\s*\n(.*?)\n```", text, re.DOTALL)
    assert match is not None
    parsed = json.loads(match.group(1))
    assert isinstance(parsed, dict)
    return parsed


def _write_ledger(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "FEATURE_LEDGER.md"
    path.write_text(
        "# Test Feature Ledger\n\n```yaml\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
        + "\n```\n",
        encoding="utf-8",
    )
    return path


def _write_research_matrix(
    tmp_path: Path,
    payload: dict[str, object],
    *,
    status_overrides: dict[int, str] | None = None,
) -> Path:
    raw_features = payload["features"]
    assert isinstance(raw_features, list)
    lines = ["# Test Research Matrix", "", "| ID | Feature | Status |", "|---|---|---|"]
    for feature in raw_features:
        assert isinstance(feature, dict)
        feature_id = feature["id"]
        assert isinstance(feature_id, int)
        status = (status_overrides or {}).get(feature_id, str(feature["matrix_status"]))
        lines.append(
            f"| {feature_id} | **{feature.get('name', f'Feature {feature_id}')}** | "
            f"{STATUS_SYMBOLS[status]} |"
        )
    path = tmp_path / "RESEARCH_ADOPTION_MATRIX.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_default_check_validates_current_ledger_integrity_without_research_parity() -> None:
    errors = validator._validate_feature_ledger(  # noqa: SLF001
        LEDGER_PATH, MATRIX_PATH, research_parity=False
    )

    assert errors == []


def test_research_parity_is_opt_in_and_reports_historical_status_mismatches(
    tmp_path: Path,
) -> None:
    payload = _ledger_payload()
    raw_features = payload["features"]
    assert isinstance(raw_features, list)
    first_feature = raw_features[0]
    assert isinstance(first_feature, dict)
    feature_id = first_feature["id"]
    assert isinstance(feature_id, int)
    actual_status = str(first_feature["matrix_status"])
    mismatched_status = next(status for status in STATUS_SYMBOLS if status != actual_status)
    matrix_path = _write_research_matrix(
        tmp_path, payload, status_overrides={feature_id: mismatched_status}
    )
    default_errors = validator._validate_feature_ledger(  # noqa: SLF001
        LEDGER_PATH, matrix_path, research_parity=False
    )
    parity_errors = validator._validate_feature_ledger(  # noqa: SLF001
        LEDGER_PATH, matrix_path, research_parity=True
    )

    assert default_errors == []
    mismatch_errors = [error for error in parity_errors if "does not match matrix status" in error]
    assert mismatch_errors == [
        f"Feature {feature_id} matrix_status {actual_status} "
        f"does not match matrix status {mismatched_status}."
    ]


def test_unknown_dependency_fails_without_hiding_the_reference_error(tmp_path: Path) -> None:
    payload = copy.deepcopy(_ledger_payload())
    features = payload["features"]
    assert isinstance(features, list)
    feature = features[0]
    assert isinstance(feature, dict)
    feature["depends_on"] = [9999]

    ledger_path = _write_ledger(tmp_path, payload)
    errors = validator._validate_feature_ledger(  # noqa: SLF001
        ledger_path, MATRIX_PATH, research_parity=False
    )

    assert "Feature 1 depends_on references unknown feature 9999." in errors


def test_default_check_rejects_unexpected_ledger_ids_without_matrix_parity(tmp_path: Path) -> None:
    payload = copy.deepcopy(_ledger_payload())
    features = payload["features"]
    assert isinstance(features, list)
    feature = features[0]
    assert isinstance(feature, dict)
    feature["id"] = 9999

    ledger_path = _write_ledger(tmp_path, payload)
    errors = validator._validate_feature_ledger(  # noqa: SLF001
        ledger_path, MATRIX_PATH, research_parity=False
    )

    assert any(
        error.startswith("Ledger IDs must be exactly 1 through 168: missing=[1], extra=[9999]")
        for error in errors
    )


def test_malformed_dependency_shape_fails_validation(tmp_path: Path) -> None:
    payload = copy.deepcopy(_ledger_payload())
    features = payload["features"]
    assert isinstance(features, list)
    feature = features[0]
    assert isinstance(feature, dict)
    feature["dependencies"] = ["not-a-feature-id"]

    ledger_path = _write_ledger(tmp_path, payload)
    errors = validator._validate_feature_ledger(  # noqa: SLF001
        ledger_path, MATRIX_PATH, research_parity=False
    )

    assert "Feature 1 dependencies must be a list of feature IDs." in errors


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("dependencies", None),
        ("dependencies", 1),
        ("dependencies", [{"id": 2}]),
        ("dependencies", [True]),
        ("depends_on", None),
        ("depends_on", 1),
        ("depends_on", [{"id": 2}]),
        ("depends_on", [True]),
    ],
)
def test_invalid_dependency_shapes_return_errors_without_crashing(
    tmp_path: Path, field_name: str, invalid_value: object
) -> None:
    payload = copy.deepcopy(_ledger_payload())
    features = payload["features"]
    assert isinstance(features, list)
    feature = features[0]
    assert isinstance(feature, dict)
    feature[field_name] = invalid_value

    ledger_path = _write_ledger(tmp_path, payload)
    errors = validator._validate_feature_ledger(  # noqa: SLF001
        ledger_path, MATRIX_PATH, research_parity=False
    )

    assert f"Feature 1 {field_name} must be a list of feature IDs." in errors


def test_bool_feature_id_is_rejected_without_being_treated_as_int(tmp_path: Path) -> None:
    payload = copy.deepcopy(_ledger_payload())
    features = payload["features"]
    assert isinstance(features, list)
    feature = features[0]
    assert isinstance(feature, dict)
    feature["id"] = True

    ledger_path = _write_ledger(tmp_path, payload)
    errors = validator._validate_feature_ledger(  # noqa: SLF001
        ledger_path, MATRIX_PATH, research_parity=False
    )

    assert "Feature <unknown> has non-integer id." in errors
    assert any(error.startswith("Ledger IDs must be exactly 1 through 168") for error in errors)


def test_excluded_null_returns_shape_error_without_crashing(tmp_path: Path) -> None:
    payload = copy.deepcopy(_ledger_payload())
    features = payload["features"]
    assert isinstance(features, list)
    feature = features[0]
    assert isinstance(feature, dict)
    feature["excluded"] = None

    ledger_path = _write_ledger(tmp_path, payload)
    errors = validator._validate_feature_ledger(  # noqa: SLF001
        ledger_path, MATRIX_PATH, research_parity=False
    )

    assert "Feature 1 excluded must be an object." in errors


def test_success_message_derives_lifecycle_counts_from_input() -> None:
    payload = _ledger_payload()
    raw_features = payload["features"]
    assert isinstance(raw_features, list)
    features = {feature["id"]: feature for feature in raw_features if isinstance(feature, dict)}
    counts = Counter(str(feature.get("matrix_status")) for feature in features.values())

    message = validator._success_message(features)  # noqa: SLF001

    assert "ledger lifecycle counts (not accepted completion)" in message
    assert f"{len(features)} ledger features validated" in message
    assert "2 excluded" in message
    assert "166 included" in message
    for status in validator.LIFECYCLE_STATUS_ORDER:
        assert f"{status}={counts[status]}" in message
