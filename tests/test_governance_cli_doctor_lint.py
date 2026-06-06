# ruff: noqa: E402

"""Doctor and governance lint CLI tests."""

from __future__ import annotations

import json
import os
import subprocess
from typing import Any

import asyncpg
import pytest

pytestmark = pytest.mark.slow

from triple_hybrid_rag import cli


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
