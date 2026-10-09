#!/usr/bin/env python3
"""Record a trusted local operator review for one manual phone-case assessment.

Receipt JSON template:

{
  "case_id": "V1.1",
  "status": "PASS",
  "call_sid": "CA...",
  "participant_observed": true,
  "operator_notes": "Human reviewed the call and matching artifacts.",
  "artifact_paths": ["relative/path/inside-run-dir.txt"]
}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from voice_agent.call_validation.manifest import CASES  # noqa: E402
from voice_agent.call_validation.runner import (  # noqa: E402
    SuiteRun,
    open_run,
    record_receipt,
    validate_run_current,
)

ALLOWED_STATUSES = {"PASS", "FAIL", "INCONCLUSIVE", "BLOCKED"}
CASE_TO_GROUP = {str(case["id"]): str(case["call"]) for case in CASES}


def record_manual_case(suite: SuiteRun, payload: Mapping[str, Any]) -> dict[str, str]:
    """Validate and record one manual phone-case review receipt."""

    validate_run_current(suite)
    case_id = _required_string(payload, "case_id")
    status = _required_string(payload, "status").upper()
    call_sid = _required_string(payload, "call_sid")
    operator_notes = _required_string(payload, "operator_notes")
    participant_observed = payload.get("participant_observed")

    if _has_gate_fields(payload):
        raise ValueError("manual case review payload must not target gates")
    if case_id not in CASE_TO_GROUP:
        raise ValueError(f"unknown manual case_id: {case_id}")
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"invalid manual case status: {status}")
    if not isinstance(participant_observed, bool):
        raise ValueError("participant_observed must be a boolean")
    if status == "PASS" and participant_observed is not True:
        raise ValueError("PASS requires participant_observed=true")

    _require_closed_manual_binding(
        suite, call_sid=call_sid, expected_group=CASE_TO_GROUP[case_id]
    )
    artifacts = _reviewed_artifacts(
        suite, payload.get("artifact_paths"), require_nonempty=status == "PASS"
    )

    receipt_id = record_receipt(
        suite,
        {
            "case_id": case_id,
            "call_sid": call_sid,
            "status": status,
            "kind": "manual_phone_case_review",
            "evidence": {
                "source": "trusted_local_operator",
                "trusted_human_review": True,
                "auto_approval": False,
                "participant_observed": participant_observed,
                "operator_notes": operator_notes,
                "required_artifacts": artifacts,
            },
        },
    )
    return {"case": case_id, "status": status, "receiptid": receipt_id}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record a trusted local manual phone-case review receipt"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--suite-env",
        type=Path,
        help="Optional non-secret call-suite env overlay loaded before validation",
    )
    parser.add_argument("--receipt", type=Path, required=True, help="Receipt JSON file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.suite_env is not None:
            from manual_call_config import load_suite_env

            load_suite_env(REPO_ROOT, args.suite_env)
        suite = open_run(REPO_ROOT, args.run_dir)
        payload = json.loads(args.receipt.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("receipt JSON must be an object")
        result = record_manual_case(suite, payload)
    except Exception as exc:  # noqa: BLE001
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


def _required_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} is required")
    return value.strip()


def _has_gate_fields(payload: Mapping[str, Any]) -> bool:
    if "gate_id" in payload:
        return True
    if payload.get("target_type") == "gate":
        return True
    return "target_id" in payload


def _require_closed_manual_binding(
    suite: SuiteRun, *, call_sid: str, expected_group: str
) -> None:
    uri = suite.db_path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT call_sid, case_group, closed_at, invalidated_at
            FROM call_bindings
            WHERE call_sid = ?
            """,
            (call_sid,),
        ).fetchone()
    if row is None:
        raise ValueError("call_sid is not bound to this suite run")
    case_group = str(row["case_group"] or "")
    if case_group.startswith("REHEARSAL:"):
        raise ValueError("manual case review cannot use a rehearsal binding")
    if case_group != expected_group:
        raise ValueError(f"case requires call group {expected_group}, not {case_group}")
    if row["closed_at"] is None:
        raise ValueError("manual case review requires a closed manual binding")


def _reviewed_artifacts(
    suite: SuiteRun, value: Any, *, require_nonempty: bool
) -> list[dict[str, str]]:
    if value is None:
        paths: list[Any] = []
    elif isinstance(value, list):
        paths = value
    else:
        raise ValueError("artifact_paths must be a list")
    if require_nonempty and not paths:
        raise ValueError("PASS requires at least one artifact path")
    artifacts: list[dict[str, str]] = []
    for raw_path in paths:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("artifact_paths entries must be nonempty strings")
        artifact_path = _resolve_run_artifact(suite, raw_path.strip())
        digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
        artifacts.append(
            {
                "artifact_path": artifact_path.relative_to(suite.run_dir.resolve()).as_posix(),
                "sha256": digest,
            }
        )
    return artifacts


def _resolve_run_artifact(suite: SuiteRun, reference: str) -> Path:
    candidate = Path(reference)
    if candidate.is_absolute():
        path = candidate
    else:
        path = suite.run_dir / candidate
    resolved = path.resolve(strict=True)
    run_dir = suite.run_dir.resolve()
    try:
        resolved.relative_to(run_dir)
    except ValueError as exc:
        raise ValueError("artifact path must stay inside run_dir") from exc
    if resolved.is_symlink():
        raise ValueError("artifact path must not be a symlink")
    if not resolved.is_file():
        raise ValueError("artifact path must be a file")
    if resolved.stat().st_size <= 0:
        raise ValueError("artifact path must be nonempty")
    return resolved


if __name__ == "__main__":
    raise SystemExit(main())
