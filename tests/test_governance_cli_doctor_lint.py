# ruff: noqa: E402

"""Doctor and governance lint CLI tests."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import asyncpg
import pytest

pytestmark = pytest.mark.slow

from triple_hybrid_rag import cli
from triple_hybrid_rag.governance import lint as governance_lint
from triple_hybrid_rag.tool_validator import (
    SourceLocation,
    ToolValidationError,
    ToolValidationReport,
)


def test_doctor_json_no_db_runs_without_infrastructure(capsys: pytest.CaptureFixture[str]) -> None:
    args = cli._build_parser().parse_args(["doctor", "--json", "--no-db"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["command"] == "doctor"
    assert payload["status"] == "pass"
    assert payload["summary"]["passed"] is True
    assert payload["metadata"]["db_skipped"] is True
    assert payload["metadata"]["read_only"] is True
    assert any(
        dep["name"] == "postgres" and dep["skipped"] is True for dep in payload["dependencies"]
    )


def test_doctor_db_unavailable_maps_to_exit_code_3(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def unavailable_connect(*args: Any, **kwargs: Any) -> None:
        raise OSError("could not connect to /very/private/socket with password=secret-token")

    monkeypatch.setattr(asyncpg, "connect", unavailable_connect)
    args = cli._build_parser().parse_args(["doctor", "--json"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 3
    assert payload["status"] == "unavailable"
    assert payload["summary"]["passed"] is False
    assert payload["findings"][0]["code"] == "DOCTOR_DB_UNAVAILABLE"
    rendered = json.dumps(payload)
    assert "/very/private" not in rendered
    assert "secret-token" not in rendered
    assert "OSError" in rendered


def test_doctor_db_check_is_read_only_and_closes_connection(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    class FakeConnection:
        async def fetchval(self, query: str) -> int:
            calls.append(query)
            return 1

        async def close(self) -> None:
            calls.append("close")

    async def connect(*args: Any, **kwargs: Any) -> FakeConnection:
        calls.append("connect")
        return FakeConnection()

    monkeypatch.setattr(asyncpg, "connect", connect)
    args = cli._build_parser().parse_args(["doctor", "--json"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert calls == ["connect", "SELECT 1", "close"]
    postgres = next(dep for dep in payload["dependencies"] if dep["name"] == "postgres")
    assert postgres["available"] is True
    assert postgres["read_only"] is True
    assert postgres["statement"] == "SELECT 1"


def test_lint_json_strict_is_governance_only_and_does_not_call_source_linters(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def forbidden_subprocess(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("thr lint must not invoke subprocess linters")

    def forbidden_system(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("thr lint must not invoke shell linters")

    monkeypatch.setattr(subprocess, "run", forbidden_subprocess)
    monkeypatch.setattr(os, "system", forbidden_system)
    args = cli._build_parser().parse_args(["lint", "--json", "--strict"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["command"] == "lint"
    assert payload["status"] == "pass"
    assert payload["findings"] == []
    assert payload["metadata"]["lint_scope"] == "governance_data_contracts"
    assert payload["metadata"]["source_code_lint_invoked"] is False
    assert payload["metadata"]["mutates_files"] is False
    assert payload["metadata"]["feature_completion_scope_count"] == 166
    assert payload["metadata"]["feature_completion_missing_verified_module_evidence_count"] == 0
    assert payload["metadata"]["feature_completion_candidate_code_reference_count"] > 0
    assert payload["metadata"][
        "feature_completion_missing_verified_interface_evidence_count"
    ] == sum(
        1 for record in governance_lint.feature_completion_records() if record["missing_interfaces"]
    )
    assert payload["metadata"]["feature_completion_pending_validation_count"] > 0


def test_lint_reports_invalid_capability_completion_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bad_records() -> list[dict[str, Any]]:
        return [
            {
                "feature_id": 74,
                "capability_id": "excluded_feature",
                "declared_interfaces": [],
                "actual_module_evidence": "not-a-list",
                "implementation_state": "done",
                "validation_state": "claimed",
            }
        ]

    monkeypatch.setattr(governance_lint, "feature_completion_records", bad_records)

    report = governance_lint.run_lint(tenant="default", collection=None)

    codes = {finding.code for finding in report.findings}
    assert report.status == "fail"
    assert "LINT_CAPABILITY_SCOPE_COUNT" in codes
    assert "LINT_CAPABILITY_EXCLUDED_FEATURE_IN_SCOPE" in codes
    assert "LINT_CAPABILITY_MISSING_INTERFACES" in codes
    assert "LINT_CAPABILITY_INVALID_EVIDENCE" in codes
    assert "LINT_CAPABILITY_INVALID_LIFECYCLE" in codes
    assert "LINT_CAPABILITY_INVALID_VALIDATION_STATE" in codes


def test_lint_accepts_bound_feature_acceptance_record(monkeypatch: pytest.MonkeyPatch) -> None:
    records = [dict(record) for record in governance_lint.feature_completion_records()]
    accepted = dict(records[0])
    capability_id = accepted["capability_id"]
    accepted["validation_state"] = "accepted"
    accepted["acceptance"] = {
        "validation_state": "accepted",
        "accepted": True,
        "blockers": [],
        "evidence": {
            "gate_id": "feature-acceptance.example",
            "latest_run_id": "run-accepted",
            "required_for": [capability_id],
            "capability_id": capability_id,
            "binding": {
                "tenant_id": "tenant-a",
                "config_fingerprint": "cfg",
                "model_fingerprint": "model",
                "corpus_fingerprint": "corpus",
                "schema_revision": "schema",
                "code_revision": "code",
            },
            "interfaces": accepted["declared_interfaces"],
        },
    }
    records[0] = accepted

    monkeypatch.setattr(governance_lint, "feature_completion_records", lambda: records)

    report = governance_lint.run_lint(tenant="default", collection=None)

    assert report.status == "pass"
    assert report.metadata["feature_completion_pending_validation_count"] == 165
    assert all(
        finding.code != "LINT_CAPABILITY_INVALID_VALIDATION_STATE" for finding in report.findings
    )


def test_lint_rejects_accepted_state_without_bound_acceptance_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = [dict(record) for record in governance_lint.feature_completion_records()]
    accepted = dict(records[0])
    accepted["validation_state"] = "accepted"
    accepted["acceptance"] = {
        "validation_state": "accepted",
        "accepted": True,
        "blockers": [],
        "evidence": {},
    }
    records[0] = accepted

    monkeypatch.setattr(governance_lint, "feature_completion_records", lambda: records)

    report = governance_lint.run_lint(tenant="default", collection=None)

    assert report.status == "fail"
    assert any(
        finding.code == "LINT_CAPABILITY_INVALID_VALIDATION_STATE"
        and finding.location == {"feature_id": accepted["feature_id"]}
        for finding in report.findings
    )


def test_lint_runs_tool_schema_validator_and_reports_contract_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = ToolValidationReport(
        checked_count=1,
        errors=(
            ToolValidationError(
                provider="openai",
                tool_name="bad_tool",
                message="Tool input schemas must set additionalProperties to false.",
                source=SourceLocation(
                    path=Path("src/triple_hybrid_rag/mcp_contract.py"),
                    line=12,
                ),
                schema_path="$.function.parameters.additionalProperties",
            ),
        ),
    )
    monkeypatch.setattr(governance_lint, "_validate_repository_tool_contracts", lambda: report)

    lint_report = governance_lint.run_lint(tenant="default", collection=None)

    assert lint_report.status == "fail"
    assert lint_report.metadata["tool_schema_checked_count"] == 1
    assert lint_report.metadata["tool_schema_error_count"] == 1
    finding = next(f for f in lint_report.findings if f.code == "LINT_TOOL_SCHEMA_INVALID")
    assert finding.resource_id == "openai:bad_tool"
    assert finding.location == {
        "source": "src/triple_hybrid_rag/mcp_contract.py:12",
        "schema_path": "$.function.parameters.additionalProperties",
    }


def test_lint_fails_when_no_tool_schemas_are_discovered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = ToolValidationReport(checked_count=0, errors=())
    monkeypatch.setattr(governance_lint, "_validate_repository_tool_contracts", lambda: report)

    lint_report = governance_lint.run_lint(tenant="default", collection=None)

    assert lint_report.status == "fail"
    assert lint_report.metadata["tool_schema_checked_count"] == 0
    assert lint_report.metadata["tool_schema_error_count"] == 0
    finding = next(
        finding
        for finding in lint_report.findings
        if finding.code == "LINT_TOOL_SCHEMA_NOT_DISCOVERED"
    )
    assert finding.severity == "error"
    assert finding.resource_id == "triple_hybrid_rag.mcp_contract"
    assert finding.location == {"checked_count": 0}


def test_lint_strict_returns_findings_for_unsafe_feature_gate(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RAG_CODE_INGESTION_ENABLED", "true")
    monkeypatch.setenv("RAG_CODE_INGESTION_MODE", "code")
    args = cli._build_parser().parse_args(["lint", "--json", "--strict"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 1
    assert payload["status"] == "fail"
    assert any(finding["code"] == "LINT_FEATURE_GATE_ENABLED" for finding in payload["findings"])


def test_doctor_lint_outputs_redact_secret_paths_prompts_and_document_text(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def unavailable_connect(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError(
            "Bearer sk-test-secret-token-123456789 prompt=/tmp/private/prompts/raw.txt "
            "document_text=private corpus text"
        )

    monkeypatch.setattr(asyncpg, "connect", unavailable_connect)
    args = cli._build_parser().parse_args(["doctor", "--json"])

    with pytest.raises(SystemExit):
        cli._run_governance(args)

    rendered = capsys.readouterr().out
    assert "sk-test-secret" not in rendered
    assert "/tmp/private" not in rendered
    assert "private corpus text" not in rendered
    assert "raw.txt" not in rendered
