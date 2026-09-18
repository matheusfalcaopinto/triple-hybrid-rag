# ruff: noqa: E402

"""Governance CLI framework contract tests."""

from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.slow

from triple_hybrid_rag import cli
from triple_hybrid_rag.governance import (
    GOVERNANCE_COMMANDS,
    GovernanceFinding,
    GovernanceReport,
    exit_code_for_report,
    render_governance_human,
    render_governance_json,
    run_governance_command,
)
from triple_hybrid_rag.governance.exit_codes import GovernanceExitCode


def test_governance_commands_parse_common_flags() -> None:
    parser = cli._build_parser()

    for command in GOVERNANCE_COMMANDS:
        args = parser.parse_args(
            [
                command,
                "--json",
                "--tenant",
                "tenant-a",
                "--collection",
                "docs",
                "--strict",
                "--fail-on",
                "warning",
            ]
        )

        assert args.command == command
        assert args.json is True
        assert args.tenant == "tenant-a"
        assert args.collection == "docs"
        assert args.strict is True
        assert args.fail_on == "warning"

    doctor_args = parser.parse_args(["doctor", "--json", "--no-db"])
    assert doctor_args.no_db is True


def test_governance_output_flag_is_only_on_export_wiki() -> None:
    parser = cli._build_parser()

    args = parser.parse_args(["export-wiki", "--output", "wiki.zip"])
    assert args.output == "wiki.zip"

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["doctor", "--output", "not-allowed"])
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["lint", "--no-db"])
    assert exc_info.value.code == 2


def test_governance_json_schema_key_order_and_finding_shape() -> None:
    report = GovernanceReport(
        command="lint",
        status="fail",
        tenant="tenant-a",
        collection="docs",
        summary={"passed": False, "finding_count": 1},
        findings=[
            GovernanceFinding(
                id="finding-1",
                severity="warning",
                code="GOV_WARN",
                message="safe governance warning",
                resource_type="document",
                resource_id="doc-1",
                location={"path": "relative/path.md", "line": 7},
            )
        ],
        dependencies=[{"name": "postgres", "available": True}],
        metadata={"framework_version": "governance.v1"},
    )

    payload = json.loads(render_governance_json(report))

    assert list(payload.keys()) == [
        "command",
        "status",
        "tenant",
        "collection",
        "summary",
        "findings",
        "dependencies",
        "metadata",
    ]
    assert list(payload["findings"][0].keys()) == [
        "id",
        "severity",
        "code",
        "message",
        "resource_type",
        "resource_id",
        "location",
    ]
    assert payload["command"] == "lint"
    assert payload["summary"] == {"passed": False, "finding_count": 1}
    assert payload["findings"][0]["severity"] == "warning"
    assert payload["findings"][0]["message"] == "safe governance warning"
    assert payload["findings"][0]["resource_id"] == "doc-1"

    rendered_human = render_governance_human(report)
    assert "safe governance warning" in rendered_human


def test_governance_exit_code_mapping_honors_thresholds_and_statuses() -> None:
    warning_report = GovernanceReport(
        command="lint",
        status="fail",
        tenant="tenant-a",
        collection=None,
        summary={},
        findings=[
            GovernanceFinding(
                id="finding-1",
                severity="warning",
                code="GOV_WARN",
                message="warning",
                resource_type="document",
                resource_id="doc-1",
            )
        ],
    )

    assert exit_code_for_report(warning_report, fail_on="error") == GovernanceExitCode.PASS
    assert exit_code_for_report(warning_report, fail_on="warning") == GovernanceExitCode.FINDINGS
    assert exit_code_for_report(warning_report, strict=True) == GovernanceExitCode.FINDINGS

    invalid_report = GovernanceReport("doctor", "invalid", "tenant-a", None, {})
    unavailable_report = GovernanceReport("doctor", "unavailable", "tenant-a", None, {})
    error_report = GovernanceReport("doctor", "error", "tenant-a", None, {})

    assert exit_code_for_report(invalid_report) == GovernanceExitCode.INVALID_USAGE_OR_CONFIG
    assert exit_code_for_report(unavailable_report) == GovernanceExitCode.DEPENDENCY_UNAVAILABLE
    assert exit_code_for_report(error_report) == GovernanceExitCode.INTERNAL_ERROR


def test_governance_framework_fails_if_command_is_registered_without_dispatcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triple_hybrid_rag.governance.framework as framework

    monkeypatch.setattr(framework, "GOVERNANCE_COMMANDS", (*GOVERNANCE_COMMANDS, "unhandled"))

    report = framework.run_governance_command(
        "unhandled",
        tenant="tenant-a",
        collection="docs",
    )

    assert report.status == "error"
    assert report.summary["passed"] is False
    assert report.summary["message"] == "governance command has no dispatcher implementation"
    assert report.metadata["missing_dispatcher"] == "unhandled"


def test_governance_renderers_redact_secrets_absolute_paths_prompts_and_text() -> None:
    report = GovernanceReport(
        command="doctor",
        status="fail",
        tenant="tenant-a",
        collection="docs",
        summary={
            "api_key": "sk-test-secret-token-123456789",
            "source_path": "/home/alice/private/corpus/secret.md",
            "prompt": "raw private prompt should not be rendered",
        },
        findings=[
            GovernanceFinding(
                id="finding-1",
                severity="error",
                code="GOV_SECRET",
                message="Bearer sk-test-secret-token-123456789 in /home/alice/private/corpus/secret.md",
                resource_type="document",
                resource_id="doc-1",
                location={"path": "/home/alice/private/corpus/secret.md", "line": 12},
            )
        ],
        dependencies=[{"name": "postgres", "error": "password=raw-secret failed"}],
        metadata={"document_text": "sensitive document text should be hashed"},
    )

    rendered_json = render_governance_json(report)
    rendered_human = render_governance_human(report)
    combined = rendered_json + rendered_human

    assert "sk-test-secret" not in combined
    assert "/home/alice/private" not in combined
    assert "raw private prompt" not in combined
    assert "sensitive document text" not in combined
    assert "sha256:" in combined
    assert "secret.md" in combined

    payload = json.loads(rendered_json)
    message = payload["findings"][0]["message"]
    assert isinstance(message, str)
    assert "Bearer" not in message
    assert "sk-test-secret" not in message
    assert "/home/alice/private" not in message
    assert "secret.md" in message


def test_governance_default_summary_message_remains_readable() -> None:
    args = cli._build_parser().parse_args(
        ["doctor", "--json", "--no-db", "--tenant", "tenant-a", "--collection", "docs"]
    )
    report = run_governance_command(
        args.command,
        tenant=args.tenant,
        collection=args.collection,
        no_db=args.no_db,
    )

    payload = json.loads(render_governance_json(report))

    assert payload["summary"]["message"] == "doctor checks passed"
    assert isinstance(payload["summary"]["message"], str)
    assert "sha256:" not in payload["summary"]["message"]


def test_run_governance_framework_command_exits_zero_and_prints_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = cli._build_parser().parse_args(["doctor", "--json", "--no-db", "--tenant", "tenant-a"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 0
    assert payload["command"] == "doctor"
    assert payload["status"] == "pass"
    assert payload["tenant"] == "tenant-a"
    assert payload["metadata"]["read_only"] is True


@pytest.mark.parametrize("command", GOVERNANCE_COMMANDS)
def test_governance_unexpected_exception_maps_to_exit_code_4(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def raise_unexpected(*args: object, **kwargs: object) -> GovernanceReport:
        raise RuntimeError("secret-token from /private/runtime should be redacted")

    import triple_hybrid_rag.governance as governance_module

    monkeypatch.setattr(governance_module, "run_governance_command", raise_unexpected)
    args = cli._build_parser().parse_args([command, "--json", "--tenant", "tenant-a"])

    with pytest.raises(SystemExit) as exc_info:
        cli._run_governance(args)

    payload = json.loads(capsys.readouterr().out)
    assert exc_info.value.code == 4
    assert payload["command"] == command
    assert payload["status"] == "error"
    assert payload["findings"][0]["code"] == "GOVERNANCE_UNEXPECTED_ERROR"
    assert payload["metadata"]["read_only"] is True
    rendered = json.dumps(payload)
    assert "secret-token" not in rendered
    assert "/private/runtime" not in rendered
