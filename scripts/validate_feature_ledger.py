# pyright: reportAny=false, reportExplicitAny=false, reportImplicitStringConcatenation=false
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
"""Validate the canonical feature ledger and optional historical research parity."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_STATUSES: frozenset[str] = frozenset({"DONE", "PARTIAL", "SCAFFOLD", "GATED", "ABSENT"})
VALID_PUBLIC_SURFACES: frozenset[str] = frozenset({"library", "CLI", "API", "dashboard", "none"})
REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "category",
    "name",
    "matrix_status",
    "source_repo",
    "effort",
    "plan_task_ref",
    "capability_id",
    "config_flag",
    "dependencies",
    "depends_on",
    "storage_impact",
    "public_surface",
    "excluded",
)
STATUS_BY_SYMBOL: dict[str, str] = {
    "✅ DONE": "DONE",
    "⚠️ PARTIAL": "PARTIAL",
    "🔧 SCAFFOLD": "SCAFFOLD",
    "🚫 GATED": "GATED",
    "❌ ABSENT": "ABSENT",
}
FEATURE_ROW_PATTERN = re.compile(
    r"^\|\s+(?P<id>\d+)\s+\|\s+\*\*(?P<name>.+?)\*\*\s+\|\s+"
    r"(?P<status>.+?)\s+\|"
)
CROSS_CUTTING_ROW_PATTERN = re.compile(r"^\|\s+(?P<id>16[1-8])\s+\|")
FENCED_BLOCK_PATTERN = re.compile(r"```yaml\s*(?P<body>.*?)\s*```", re.DOTALL)
EXPECTED_TOTAL = 168
EXPECTED_EXCLUDED = 2
EXPECTED_IDS: frozenset[int] = frozenset(range(1, EXPECTED_TOTAL + 1))
LIFECYCLE_STATUS_ORDER: tuple[str, ...] = ("DONE", "PARTIAL", "GATED", "SCAFFOLD", "ABSENT")


@dataclass
class CliArgs:
    """Parsed command-line arguments."""

    check: bool = False
    input: Path | None = None
    matrix: Path | None = None
    research_parity: bool = False


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_input_path() -> Path:
    return _repo_root() / "docs" / "FEATURE_LEDGER.md"


def _default_matrix_path() -> Path:
    return _repo_root() / "docs" / "RESEARCH_ADOPTION_MATRIX.md"


def _extract_ledger(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    if not path.exists():
        return None, [f"Input file not found: {path}"]

    text = path.read_text(encoding="utf-8")
    match = FENCED_BLOCK_PATTERN.search(text)
    if match is None:
        return None, ["Ledger must contain a fenced yaml block."]

    try:
        parsed = json.loads(match.group("body"))
    except json.JSONDecodeError as exc:
        return None, [f"Ledger fenced block is not valid JSON/YAML subset: {exc}"]

    if not isinstance(parsed, dict):
        return None, ["Ledger root must be an object."]
    return parsed, []


def _extract_matrix_ids(path: Path) -> tuple[set[int], dict[int, str], list[str]]:
    if not path.exists():
        return set(), {}, [f"Matrix file not found: {path}"]

    ids: set[int] = set()
    statuses: dict[int, str] = {}
    in_cross_cutting = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## 14. Cross-Cutting Architectural Patterns"):
            in_cross_cutting = True
            continue
        if in_cross_cutting and line.startswith("---"):
            in_cross_cutting = False

        row_match = FEATURE_ROW_PATTERN.match(line)
        if row_match is not None:
            feature_id = int(row_match.group("id"))
            status = STATUS_BY_SYMBOL.get(row_match.group("status").strip())
            if status is not None:
                ids.add(feature_id)
                statuses[feature_id] = status
                continue

        cross_match = CROSS_CUTTING_ROW_PATTERN.match(line)
        if in_cross_cutting and cross_match is not None:
            feature_id = int(cross_match.group("id"))
            ids.add(feature_id)
            statuses[feature_id] = "ABSENT"

    return ids, statuses, []


def _is_feature_id(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_required_fields(feature: dict[str, Any], feature_id: int) -> list[str]:
    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in feature:
            errors.append(f"Feature {feature_id} missing required field: {field}")
    return errors


def _validate_feature_shape(feature: Any) -> tuple[int | None, list[str]]:
    if not isinstance(feature, dict):
        return None, ["Feature entry must be an object."]

    raw_id = feature.get("id")
    feature_id = raw_id if _is_feature_id(raw_id) else None
    display_id = feature_id if feature_id is not None else "<unknown>"
    errors = _validate_required_fields(feature, int(feature_id or 0))

    if feature_id is None:
        errors.append(f"Feature {display_id} has non-integer id.")

    if feature.get("matrix_status") not in VALID_STATUSES:
        errors.append(f"Feature {display_id} has invalid matrix_status.")

    if not isinstance(feature.get("source_repo"), list):
        errors.append(f"Feature {display_id} source_repo must be a list.")

    for field_name in ("dependencies", "depends_on"):
        values = feature.get(field_name)
        if not isinstance(values, list) or not all(_is_feature_id(value) for value in values):
            errors.append(f"Feature {display_id} {field_name} must be a list of feature IDs.")

    storage = feature.get("storage_impact")
    if not isinstance(storage, dict):
        errors.append(f"Feature {display_id} storage_impact must be an object.")
    else:
        if not isinstance(storage.get("yes"), bool):
            errors.append(f"Feature {display_id} storage_impact.yes must be boolean.")
        tables = storage.get("tables")
        if not isinstance(tables, list) or not all(isinstance(table, str) for table in tables):
            errors.append(f"Feature {display_id} storage_impact.tables must be a list of strings.")

    public_surface = feature.get("public_surface")
    if not isinstance(public_surface, list) or not public_surface:
        errors.append(f"Feature {display_id} public_surface must be a non-empty list.")
    elif any(surface not in VALID_PUBLIC_SURFACES for surface in public_surface):
        errors.append(f"Feature {display_id} public_surface contains an invalid value.")

    excluded = feature.get("excluded")
    if not isinstance(excluded, dict):
        errors.append(f"Feature {display_id} excluded must be an object.")
    else:
        if not isinstance(excluded.get("value"), bool):
            errors.append(f"Feature {display_id} excluded.value must be boolean.")
        reason = excluded.get("reason")
        if not isinstance(reason, str):
            errors.append(f"Feature {display_id} excluded.reason must be a string.")
        if excluded.get("value") is True and not reason:
            errors.append(f"Feature {display_id} excluded.reason is required when excluded.")

    return feature_id, errors


def _find_cycles(features: dict[int, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    visiting: set[int] = set()
    visited: set[int] = set()

    def visit(feature_id: int, path: list[int]) -> None:
        if feature_id in visited:
            return
        if feature_id in visiting:
            cycle_start = path.index(feature_id)
            cycle = path[cycle_start:] + [feature_id]
            errors.append(
                "Circular dependency detected: " + " -> ".join(str(item) for item in cycle)
            )
            return
        visiting.add(feature_id)
        dependency_ids = features[feature_id].get("depends_on")
        if not isinstance(dependency_ids, list):
            dependency_ids = []
        for dependency_id in dependency_ids:
            if _is_feature_id(dependency_id) and dependency_id in features:
                visit(dependency_id, [*path, dependency_id])
        visiting.remove(feature_id)
        visited.add(feature_id)

    for feature_id in sorted(features):
        visit(feature_id, [feature_id])
    return errors


def _validate_exclusions(features: dict[int, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    expected_reasons = {
        74: "social simulation out of scope for RAG",
        130: "handled by active boulder graph-d3-migration.md",
    }
    excluded_ids = {
        feature_id
        for feature_id, feature in features.items()
        if isinstance(feature.get("excluded"), dict)
        and feature.get("excluded", {}).get("value") is True
    }
    if excluded_ids != set(expected_reasons):
        errors.append(
            f"Excluded feature IDs must be exactly [74, 130], got {sorted(excluded_ids)}."
        )
    for feature_id, reason in expected_reasons.items():
        excluded = features.get(feature_id, {}).get("excluded")
        actual_reason = excluded.get("reason") if isinstance(excluded, dict) else None
        if actual_reason != reason:
            errors.append(f"Feature {feature_id} excluded reason must be: {reason}")
    return errors


def _validate_research_parity(features: dict[int, dict[str, Any]], matrix_path: Path) -> list[str]:
    matrix_ids, matrix_statuses, errors = _extract_matrix_ids(matrix_path)
    if errors:
        return errors

    ledger_ids = set(features)
    if ledger_ids != matrix_ids:
        errors.append(
            "Ledger IDs do not match matrix IDs: "
            f"missing={sorted(matrix_ids - ledger_ids)}, extra={sorted(ledger_ids - matrix_ids)}"
        )

    for feature_id, expected_status in matrix_statuses.items():
        feature = features.get(feature_id)
        if feature is not None and feature.get("matrix_status") != expected_status:
            errors.append(
                f"Feature {feature_id} matrix_status {feature.get('matrix_status')} "
                f"does not match matrix status {expected_status}."
            )

    return errors


def _lifecycle_counts(features: dict[int, dict[str, Any]]) -> Counter[str]:
    return Counter(str(feature.get("matrix_status")) for feature in features.values())


def _success_message(features: dict[int, dict[str, Any]]) -> str:
    excluded_count = sum(
        1
        for feature in features.values()
        if isinstance(feature.get("excluded"), dict)
        and feature.get("excluded", {}).get("value") is True
    )
    included_count = len(features) - excluded_count
    counts = _lifecycle_counts(features)
    lifecycle_summary = ", ".join(
        f"{status}={counts.get(status, 0)}" for status in LIFECYCLE_STATUS_ORDER
    )
    return (
        f"{len(features)} ledger features validated, {excluded_count} excluded, "
        f"{included_count} included; ledger lifecycle counts "
        f"(not accepted completion): {lifecycle_summary}"
    )


def _validate_feature_ledger(
    path: Path, matrix_path: Path, *, research_parity: bool = False
) -> list[str]:
    ledger, errors = _extract_ledger(path)
    if errors or ledger is None:
        return errors

    raw_features = ledger.get("features")
    if not isinstance(raw_features, list):
        errors.append("Ledger field 'features' must be a list.")
        return errors

    features: dict[int, dict[str, Any]] = {}
    for raw_feature in raw_features:
        feature_id, feature_errors = _validate_feature_shape(raw_feature)
        errors.extend(feature_errors)
        if feature_id is not None and isinstance(raw_feature, dict):
            if feature_id in features:
                errors.append(f"Duplicate feature id: {feature_id}")
            features[feature_id] = raw_feature

    ledger_ids = set(features)
    if ledger_ids != EXPECTED_IDS:
        errors.append(
            "Ledger IDs must be exactly 1 through "
            f"{EXPECTED_TOTAL}: missing={sorted(EXPECTED_IDS - ledger_ids)}, "
            f"extra={sorted(ledger_ids - EXPECTED_IDS)}"
        )

    for feature_id, feature in features.items():
        for field_name in ("dependencies", "depends_on"):
            dependency_ids = feature.get(field_name)
            if not isinstance(dependency_ids, list):
                continue
            for dependency_id in dependency_ids:
                if _is_feature_id(dependency_id) and dependency_id not in features:
                    errors.append(
                        f"Feature {feature_id} {field_name} references unknown feature {dependency_id}."
                    )

    errors.extend(_find_cycles(features))
    errors.extend(_validate_exclusions(features))

    if len(features) != EXPECTED_TOTAL:
        errors.append(f"Expected {EXPECTED_TOTAL} features, got {len(features)}.")

    excluded_count = sum(
        1
        for feature in features.values()
        if isinstance(feature.get("excluded"), dict)
        and feature.get("excluded", {}).get("value") is True
    )
    if excluded_count != EXPECTED_EXCLUDED:
        errors.append(f"Expected {EXPECTED_EXCLUDED} excluded features, got {excluded_count}.")

    if research_parity:
        errors.extend(_validate_research_parity(features, matrix_path))

    return errors


def _validated_features(path: Path) -> tuple[dict[int, dict[str, Any]], list[str]]:
    ledger, errors = _extract_ledger(path)
    if errors or ledger is None:
        return {}, errors
    raw_features = ledger.get("features")
    if not isinstance(raw_features, list):
        return {}, ["Ledger field 'features' must be a list."]
    features: dict[int, dict[str, Any]] = {}
    for raw_feature in raw_features:
        feature_id, feature_errors = _validate_feature_shape(raw_feature)
        errors.extend(feature_errors)
        if feature_id is not None and isinstance(raw_feature, dict):
            features[feature_id] = raw_feature
    return features, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--check", action="store_true", help="Validate the feature ledger")
    _ = parser.add_argument("--input", type=Path, help="Path to the feature ledger Markdown file")
    _ = parser.add_argument("--matrix", type=Path, help="Path to the research adoption matrix")
    _ = parser.add_argument(
        "--research-parity",
        action="store_true",
        help="Also require ledger IDs and lifecycle statuses to match the historical research matrix",
    )
    args = CliArgs()
    _ = parser.parse_args(namespace=args)

    input_path = args.input if args.input is not None else _default_input_path()
    matrix_path = args.matrix if args.matrix is not None else _default_matrix_path()
    errors = _validate_feature_ledger(input_path, matrix_path, research_parity=args.research_parity)

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1

    features, feature_errors = _validated_features(input_path)
    if feature_errors:
        for error in feature_errors:
            print(error, file=sys.stderr)
        return 1
    message = _success_message(features)
    if args.check:
        print(message)
    else:
        print(f"Feature ledger is valid: {input_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
