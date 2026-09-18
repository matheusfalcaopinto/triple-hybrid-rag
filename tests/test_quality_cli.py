from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from triple_hybrid_rag.cli_quality import (
    register_quality_commands,
    run_parity_artifact,
    run_quality_command,
)
from triple_hybrid_rag.testing.cassettes import (
    CHECK_SUCCESS_MESSAGE,
    DEFAULT_TEST_TARGETS,
    build_pytest_command,
    resolve_test_targets,
    validate_cassette_policy,
)
from triple_hybrid_rag.testing.parity import BehaviorParityTest, ParityInput


def test_packaged_cassette_policy_check_works_from_unrelated_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy_path = Path(__file__).resolve().parent / "cassettes" / "cassette_policy.py"
    monkeypatch.chdir(tmp_path)

    result = validate_cassette_policy(policy_path=policy_path)

    assert result.passed is True
    assert result.diagnostics() == CHECK_SUCCESS_MESSAGE


def test_quality_cassette_command_builds_safe_replay_command(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = run_quality_command(["cassette", "--record-mode=none", "--", "-q"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "--record-mode=none --block-network" in captured.out
    assert "-q" in captured.out


def test_registered_quality_cassette_parser_accepts_nested_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="command", required=True)
    register_quality_commands(subcommands)

    parsed = parser.parse_args(["quality", "cassette", "--check"])
    exit_code = run_quality_command(parsed)
    captured = capsys.readouterr()

    assert exit_code == 0
    assert CHECK_SUCCESS_MESSAGE in captured.out


def test_quality_cassette_rejects_conflicting_record_mode_override() -> None:
    with pytest.raises(ValueError, match="record-mode"):
        run_quality_command(["cassette", "--record-mode=none", "--", "--record-mode=rewrite"])

    with pytest.raises(ValueError, match="record-mode"):
        run_quality_command(["cassette", "--record-mode=none", "--", "--record-mode", "rewrite"])


def test_quality_cassette_rejects_conflicting_network_override() -> None:
    with pytest.raises(ValueError, match="network flags"):
        run_quality_command(["cassette", "--record-mode=none", "--", "--allow-network"])


def test_cassette_targets_expand_globs_and_reject_missing(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_vcr_provider.py").write_text("def test_ok(): pass", encoding="utf-8")

    assert resolve_test_targets(["tests/test_vcr*.py"], cwd=tmp_path) == (
        "tests/test_vcr_provider.py",
    )
    with pytest.raises(FileNotFoundError, match="does not exist"):
        resolve_test_targets(["tests/missing.py"], cwd=tmp_path)
    with pytest.raises(FileNotFoundError, match="matched no files"):
        resolve_test_targets(["tests/test_live*.py"], cwd=tmp_path)


def test_quality_cassette_recording_requires_explicit_live_network(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = run_quality_command(["cassette", "--record-mode=rewrite"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "--record-mode=rewrite" in captured.out
    assert "Live recording requires --allow-live-network" in captured.out


def test_build_pytest_command_rejects_unknown_record_mode() -> None:
    with pytest.raises(ValueError, match="record_mode"):
        build_pytest_command("all", DEFAULT_TEST_TARGETS, (), block_network=True)


def test_packaged_behavior_parity_detects_retrieval_contract_regression() -> None:
    parity = BehaviorParityTest(
        name="retrieval contract",
        old_impl=lambda _payload: [{"id": "chunk-a", "score": 0.9}],
        new_impl=lambda _payload: [{"id": "chunk-b", "score": 0.8}],
    )

    result = parity.run([ParityInput(name="query", payload={"query": "alpha"})])

    assert result.passed is False
    assert "$.results[0].id" in result.diagnostics()
    assert "$.results[0].score" in result.diagnostics()


def test_quality_parity_artifact_requires_retrieval_behavior_contract(tmp_path: Path) -> None:
    artifact = tmp_path / "generic.json"
    artifact.write_text(
        json.dumps(
            {
                "type": "behavior",
                "name": "generic",
                "cases": [{"name": "case", "old_output": {"a": 1}, "new_output": {"a": 1}}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="mode='retrieval'"):
        run_parity_artifact(artifact)


def test_quality_parity_artifact_rejects_duplicate_case_names(tmp_path: Path) -> None:
    artifact = tmp_path / "duplicate.json"
    artifact.write_text(
        json.dumps(
            {
                "type": "behavior",
                "mode": "retrieval",
                "cases": [
                    {
                        "name": "query",
                        "old_output": [{"id": "chunk-a"}],
                        "new_output": [{"id": "chunk-a"}],
                    },
                    {
                        "name": "query",
                        "old_output": [{"id": "chunk-b"}],
                        "new_output": [{"id": "chunk-b"}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate behavior parity case name"):
        run_parity_artifact(artifact)


def test_quality_parity_artifact_rejects_generic_json_shape(tmp_path: Path) -> None:
    artifact = tmp_path / "generic-shape.json"
    artifact.write_text(
        json.dumps(
            {
                "type": "behavior",
                "mode": "retrieval",
                "cases": [
                    {
                        "name": "query",
                        "old_output": {"answer": "ok"},
                        "new_output": {"answer": "ok"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be a list of retrieval results"):
        run_parity_artifact(artifact)


def test_quality_parity_artifact_reports_retrieval_differences(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact = tmp_path / "retrieval.json"
    artifact.write_text(
        json.dumps(
            {
                "type": "behavior",
                "mode": "retrieval",
                "name": "retrieval parity",
                "cases": [
                    {
                        "name": "query",
                        "old_output": [{"id": "chunk-a", "score": 0.9}],
                        "new_output": [{"id": "chunk-b", "score": 0.8}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    exit_code = run_quality_command(["parity", str(artifact)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "retrieval parity" in captured.out
    assert "$.results[0].id" in captured.out


def test_quality_parity_artifact_reports_schema_migration_differences(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact = tmp_path / "migration.json"
    artifact.write_text(
        json.dumps(
            {
                "type": "schema_migration",
                "name": "document migration",
                "before": {
                    "rag_documents": [{"tenant_id": "default", "id": "doc-1", "title": "A"}]
                },
                "after": {"rag_documents": [{"tenant_id": "default", "id": "doc-1"}]},
                "identity_keys": {"rag_documents": ["tenant_id", "id"]},
            }
        ),
        encoding="utf-8",
    )

    exit_code = run_quality_command(["parity", str(artifact), "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 1
    assert payload["passed"] is False
    assert "field missing after migration" in payload["diagnostics"]


def test_packaged_quality_module_imports_outside_checkout(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from triple_hybrid_rag.testing.cassettes import build_pytest_command; "
            "print(' '.join(build_pytest_command('none', ['tests/cassettes'], [], block_network=True)))",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "-m pytest --record-mode=none --block-network tests/cassettes" in completed.stdout
