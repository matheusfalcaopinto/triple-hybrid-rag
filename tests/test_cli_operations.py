from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pytest

import triple_hybrid_rag.cli_operations as cli_operations
from triple_hybrid_rag.cli_operations import (
    register_operations_commands,
    run_operations_command,
    secret_values,
)


def _run(argv: list[str]) -> tuple[int, dict[str, object]]:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_operations_commands(subparsers)
    args = parser.parse_args(["operations", *argv])
    stream = io.StringIO()
    exit_code = run_operations_command(args, output_stream=stream)
    return exit_code, json.loads(stream.getvalue())


def test_register_operations_parser_dispatches_all_commands(tmp_path: Path) -> None:
    toml_path = tmp_path / "rag.toml"
    toml_path.write_text('rag_llm_provider = "ollama"\n')
    commands = [
        ["e2e-status"],
        [
            "tenant-context",
            "--tenant",
            "default",
            "--subject",
            "user-a",
            "--allowed-tenants",
            "default",
        ],
        ["redact", "--payload-json", '{"api_key":"sk-secret-12345678"}'],
        ["observability-status", "--tenant", "default", "--subject", "user-a"],
        ["trace-export", "--tenant", "default", "--subject", "user-a", "--query", "q"],
        ["rate-limit-check", "--tenant", "default", "--subject", "user-a"],
        ["request-id"],
        ["config-migrate", "--values-json", '{"RAG_DATABASE_URL":"postgres://secret"}'],
        ["toml-check", "--path", str(toml_path)],
        ["openapi-export"],
    ]
    for argv in commands:
        exit_code, payload = _run(argv)
        assert exit_code == 0, payload
        assert payload["command"] == argv[0]


def test_thr_main_dispatches_operations_command(monkeypatch, capsys) -> None:
    from triple_hybrid_rag import cli

    monkeypatch.setattr("sys.argv", ["thr", "operations", "request-id"])
    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "request-id"
    assert payload["middleware_bound"] is True


def test_e2e_status_uses_script_contract_without_running() -> None:
    exit_code, payload = _run(["e2e-status", "--group", "ci", "--block-network"])

    assert exit_code == 0, payload
    assert payload["executes_tests"] is False
    assert payload["executable_available"] is True
    assert payload["missing_paths"] == []
    assert "ci" in payload["available_groups"]
    assert "--block-network" in payload["pytest_command"]
    assert "requires_api_key" in payload["marker_expression"]


def test_e2e_status_does_not_report_unexecuted_tests_as_passing() -> None:
    exit_code, payload = _run(["e2e-status", "--group", "ci"])

    assert exit_code == 0  # Successfully reporting readiness does not run tests.
    assert payload["status"] == "pending"
    assert payload["execution_state"] == "not_run"
    assert payload["runner_ready"] is True


def test_e2e_status_reports_missing_runner_script_as_pending_dependency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_module = tmp_path / "site-packages" / "triple_hybrid_rag" / "cli_operations.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text("# installed module placeholder\n")
    expected_missing = tmp_path / "scripts" / "run_test_group.py"
    monkeypatch.setattr(cli_operations, "__file__", str(fake_module))

    exit_code, payload = _run(["e2e-status", "--group", "ci", "--block-network"])

    assert exit_code == 0
    assert payload["status"] == "pending"
    assert payload["execution_state"] == "not_run"
    assert payload["executes_tests"] is False
    assert payload["runner_ready"] is False
    assert payload["executable_available"] is False
    assert payload["available_groups"] == []
    assert payload["test_paths"] == []
    assert payload["missing_paths"] == [str(expected_missing)]
    assert payload["pytest_command"] == []
    assert payload["marker_expression"] == ""
    assert payload["dependency_unavailable"] == {
        "name": "run_test_group",
        "path": str(expected_missing),
        "reason": "scripts/run_test_group.py is not packaged with this installation",
    }
    assert "traceback" not in json.dumps(payload).lower()


def test_tenant_context_validates_subject_and_rejects_blank_tenant() -> None:
    exit_code, payload = _run(
        [
            "tenant-context",
            "--tenant",
            "default",
            "--subject",
            "user-a",
            "--allowed-tenants",
            "default",
        ]
    )

    assert exit_code == 0
    assert payload["request_headers"] == {
        "X-Tenant-ID": "default",
        "X-Subject-ID": "user-a",
    }
    assert payload["allowed_tenant_ids"] == ["default"]
    assert payload["store_namespace"] == "tenant:default:collection:general"
    assert payload["server_authority_required"] is True
    assert payload["header_selects_tenant_not_authorization"] is True

    exit_code, denied_payload = _run(
        ["tenant-context", "--tenant", "tenant-b", "--subject", "user-a"]
    )
    assert exit_code == 2
    assert denied_payload["status"] == "denied"
    assert denied_payload["error_code"] == "subject_tenant_not_allowed"

    exit_code, error_payload = _run(["tenant-context", "--tenant", "  "])
    assert exit_code == 2
    assert error_payload["status"] == "invalid"
    assert "tenant is required" in error_payload["error"]


def test_redact_does_not_leak_secret_literal() -> None:
    secret = "sk-test-secret-12345678"
    exit_code, payload = _run(
        [
            "redact",
            "--payload-json",
            json.dumps(
                {
                    "api_key": secret,
                    "nested": {"authorization": f"Bearer {secret}"},
                    "document_text": "private document contents",
                }
            ),
        ]
    )

    assert exit_code == 0
    rendered = json.dumps(payload, sort_keys=True)
    assert secret not in rendered
    assert "private document contents" not in rendered
    assert payload["redacted"]["api_key"]["redacted"] is True
    assert payload["redacted"]["api_key"]["hash"].startswith("sha256:")
    assert payload["redacted"]["nested"]["authorization"]["redacted"] is True


def test_trace_export_hashes_query_and_preserves_tenant_subject_boundary(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.json"
    raw_query = "private query about /home/matheus/secret.txt"
    exit_code, payload = _run(
        [
            "trace-export",
            "--tenant",
            "tenant-a",
            "--subject",
            "user-a",
            "--query",
            raw_query,
            "--stage",
            "planning",
            "--stage",
            "graph",
            "--output",
            str(trace_path),
        ]
    )

    assert exit_code == 0
    assert payload["tenant_id"] == "tenant-a"
    assert payload["subject_hash"].startswith("sha256:")
    assert payload["query_hash"].startswith("sha256:")
    assert payload["stage_count"] == 2
    assert payload["raw_query_exported"] is False
    assert raw_query not in trace_path.read_text()
    exported = json.loads(trace_path.read_text())
    assert exported["tenant_id"] == "tenant-a"
    assert exported["query"].startswith("sha256:")


def test_observability_status_reports_dependency_without_network() -> None:
    exit_code, payload = _run(
        [
            "observability-status",
            "--tenant",
            "tenant-a",
            "--subject",
            "user-a",
            "--enabled",
            "--sink",
            "otel",
            "--sink",
            "langfuse",
        ]
    )

    assert exit_code == 0
    assert payload["enabled"] is True
    assert payload["active_sinks"] == ["otel", "langfuse"]
    assert payload["network_attempted"] is False
    assert payload["external_export_attempted"] is False
    assert set(payload["dependencies"]) == {"otel", "langfuse"}


def test_rate_limit_check_returns_rejection_metadata_when_scope_exceeds_limit() -> None:
    exit_code, payload = _run(
        [
            "rate-limit-check",
            "--tenant",
            "tenant-a",
            "--subject",
            "user-a",
            "--rpm-limit",
            "1",
            "--requests",
            "2",
        ]
    )

    assert exit_code == 0
    assert payload["status"] == "limited"
    assert payload["final_decision"]["status_code"] == 429
    assert payload["final_decision"]["error"] == "rate_limit_exceeded"
    assert payload["final_decision"]["headers"]["Retry-After"]


def test_request_id_generates_uuid_and_binds_header() -> None:
    exit_code, payload = _run(["request-id"])

    assert exit_code == 0
    assert payload["uuid_like"] is True
    assert payload["request_headers"]["X-Request-ID"] == payload["request_id"]
    assert payload["context_request_id"] == payload["request_id"]
    assert payload["response_headers"]["x-request-id"] == payload["request_id"]
    assert payload["middleware_bound"] is True


def test_config_migrate_maps_legacy_without_value_leak() -> None:
    secret_url = "postgresql://user:password@localhost/db"
    exit_code, payload = _run(
        ["config-migrate", "--values-json", json.dumps({"RAG_DATABASE_URL": secret_url})]
    )

    assert exit_code == 0
    assert payload["migrated_keys"] == ["DATABASE_URL"]
    assert payload["warning_count"] == 1
    rendered = json.dumps(payload, sort_keys=True)
    assert secret_url not in rendered
    assert "password" not in rendered
    assert secret_values({"database_url_secret": secret_url}) == [secret_url]


def test_toml_check_loads_runtime_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in (
        "RAG_LLM_PROVIDER",
        "RAG_WEB_SEARCH_ENABLED",
        "RAG_RETRIEVAL_OBSERVABILITY_EXPORT_ENABLED",
    ):
        monkeypatch.delenv(key, raising=False)
    toml_path = tmp_path / "triple-hybrid-rag.toml"
    toml_path.write_text(
        'rag_llm_provider = "ollama"\n'
        "rag_web_search_enabled = true\n"
        "rag_retrieval_observability_export_enabled = true\n"
    )

    exit_code, payload = _run(["toml-check", "--path", str(toml_path)])

    assert exit_code == 0
    assert payload["loaded"] is True
    assert payload["safe_values"] == {
        "rag_llm_provider": "ollama",
        "rag_retrieval_observability_export_enabled": True,
        "rag_web_search_enabled": True,
    }


def test_openapi_export_writes_schema_without_starting_services(tmp_path: Path) -> None:
    schema_path = tmp_path / "openapi.json"
    exit_code, payload = _run(["openapi-export", "--output", str(schema_path)])

    assert exit_code == 0, payload
    assert payload["path_count"] >= 1
    assert payload["required_paths"]["/v1/query"] is True
    schema = json.loads(schema_path.read_text())
    assert schema["paths"]["/v1/query"]
