# pyright: reportAny=false, reportExplicitAny=false, reportMissingImports=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast


def test_mcp_smoke_script_runs_disabled_default_and_fixture_enabled_modes() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "smoke_mcp_surface.py"
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}

    completed = subprocess.run(
        [sys.executable, str(script_path), "--mode", "all", "--json"],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = cast(dict[str, Any], json.loads(completed.stdout))

    assert payload["status"] == "passed"
    assert payload["checks"] == ["disabled-default", "fixture-enabled"]
    assert payload["disabled_default"]["enabled"] is False
    assert payload["disabled_default"]["mounted"] is False
    assert payload["fixture_enabled"]["tool_names"] == [
        "thr_query",
        "thr_get_chunk",
        "thr_get_chunk_image",
        "thr_multi_get",
        "thr_graph_neighbors",
        "thr_schema_validate",
        "thr_provenance_check",
        "thr_eval_gate_status",
        "thr_ingestion_status",
        "thr_health",
        "thr_metrics",
        "thr_export",
    ]
    assert payload["fixture_enabled"]["denied_tool_codes"] == {
        "thr_ingest_start": "unknown_tool",
        "thr_delete_document": "unknown_tool",
        "thr_provider_configure": "unknown_tool",
        "thr_admin_lifecycle": "unknown_tool",
        "thr_reindex": "unknown_tool",
    }
    assert payload["fixture_enabled"]["failure_paths"] == [
        "missing-chunk",
        "schema-invalid",
        "tenant-denied",
        "denylisted-tools",
    ]
    assert payload["fixture_enabled"]["caps_observed"] == {
        "top_k": 2,
        "chunk_bytes": 24,
        "graph_depth": 1,
    }
    assert payload["fixture_enabled"]["redaction_checked"] is True

    combined = completed.stdout
    for forbidden in (
        "/fixture/private",
        "sk-fixture-secret",
        "Bearer fixture-token",
        "provider_internal_trace",
    ):
        assert forbidden not in combined
