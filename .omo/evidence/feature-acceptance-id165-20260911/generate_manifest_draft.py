#!/usr/bin/env python3
"""Regenerate ID165 draft evidence from current RAGConfig and source binding."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from triple_hybrid_rag.capabilities import feature_completion_records
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import build_eval_gate_binding

CAPABILITY_ID = "file_based_ipc_for_workers"
FEATURE_ID = 165
DEFAULT_TENANT_A = "resume-a-resume-51d768ac8845"
DEFAULT_TENANT_B = "resume-b-resume-51d768ac8845"
DEFAULT_FIXTURE_JSON = Path(
    "/mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json"
)
CORPUS_ID = "feature-acceptance-id165-ipc-corpus"
CORPUS_REVISION = "20260911-public-run-loop-v3-crash-window"
SUITE = "feature_acceptance_id165_filesystem_ipc"
CASES = (
    "valid_input",
    "invalid_input",
    "tenant_a_b",
    "durable_restart",
    "abrupt_crash_before_response",
)
UV_CACHE_DIR = "/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache"
DB_URL_ENV = "THR_ACCEPTANCE_DB_URL"
DB_SCOPE = "127.0.0.1:55439/thr_completion"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_fixture(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in fixture: {path}")
    return data


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    return str(path.relative_to(Path.cwd()))


def _feature_record(feature_id: int) -> dict[str, Any]:
    matches = [
        record for record in feature_completion_records() if record.get("feature_id") == feature_id
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"expected exactly one feature record for {feature_id}, got {len(matches)}"
        )
    return dict(matches[0])


def _registry_acceptance_requirements(feature_record: dict[str, Any]) -> dict[str, Any]:
    requirements = dict(feature_record.get("acceptance_requirements") or {})
    return {
        "declared_interfaces": list(feature_record.get("declared_interfaces") or []),
        "dependencies": list(
            requirements.get("dependencies") or feature_record.get("dependencies") or []
        ),
        "required_cases": list(CASES),
        "requires_abrupt_crash_window_case": True,
        "requires_durable_restart": bool(feature_record.get("requires_durable_restart")),
        "runtime_flags": list(
            requirements.get("runtime_flags") or feature_record.get("runtime_flags") or []
        ),
        "storage_resources": list(
            requirements.get("storage_resources")
            or (feature_record.get("storage_impact") or {}).get("resources")
            or []
        ),
        "storage_tables": list(
            requirements.get("storage_tables")
            or (feature_record.get("storage_impact") or {}).get("tables")
            or []
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tenant-a", default="")
    parser.add_argument("--tenant-b", default="")
    parser.add_argument("--fixture-json", type=Path, default=DEFAULT_FIXTURE_JSON)
    parser.add_argument("--database-url-env", default=DB_URL_ENV)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    artifact_root = Path(__file__).resolve().parent
    fixture = _load_fixture(args.fixture_json)
    tenant_a = args.tenant_a or str(fixture.get("tenant_a") or DEFAULT_TENANT_A)
    tenant_b = args.tenant_b or str(fixture.get("tenant_b") or DEFAULT_TENANT_B)

    corpus_dir = artifact_root / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    corpus_file = corpus_dir / "corpus.json"
    _write_json(
        corpus_file,
        {
            "id": CORPUS_ID,
            "notes": "Synthetic local IPC corpus; no providers, services, storage, or network.",
            "revision": CORPUS_REVISION,
            "tenant_a": tenant_a,
            "tenant_b": tenant_b,
        },
    )

    feature_record = _feature_record(FEATURE_ID)
    registry_requirements = _registry_acceptance_requirements(feature_record)

    config = RAGConfig()
    binding = build_eval_gate_binding(
        config=config,
        tenant_id=tenant_a,
        corpus_id=CORPUS_ID,
        corpus_revision=CORPUS_REVISION,
        corpus_dir=corpus_dir,
    ).to_dict()
    binding_path = artifact_root / "binding.draft.json"
    _write_json(binding_path, binding)
    _write_json(
        artifact_root / "draft-status.json",
        {
            "status": "draft_hold_pending_root_freeze",
            "reason": "waiting_for_root_freeze",
            "fixture_json": str(args.fixture_json) if args.fixture_json else None,
            "tenant_a": tenant_a,
            "tenant_b": tenant_b,
            "publication_status": "not_published",
        },
    )

    coverage: dict[str, list[dict[str, Any]]] = {"library": []}
    env = {
        **dict(os.environ),
        "THR_ACCEPTANCE_TENANT_A": tenant_a,
        "THR_ACCEPTANCE_TENANT_B": tenant_b,
    }
    for case_name in CASES:
        artifact_rel = f"artifacts/library-{case_name}.json"
        command = (
            f"THR_ACCEPTANCE_TENANT_A={tenant_a} THR_ACCEPTANCE_TENANT_B={tenant_b} "
            f"UV_CACHE_DIR={UV_CACHE_DIR} "
            f"uv run --no-sync python {_rel(artifact_root)}/run_ipc_acceptance.py "
            f"--case {case_name} --artifact-output {_rel(artifact_root / artifact_rel)} "
            f"--binding-json {_rel(binding_path)}"
        )
        result = subprocess.run(
            [
                sys.executable,
                str(artifact_root / "run_ipc_acceptance.py"),
                "--case",
                case_name,
                "--artifact-output",
                str(artifact_root / artifact_rel),
                "--binding-json",
                str(binding_path),
            ],
            check=False,
            env={**env, "THR_ACCEPTANCE_COMMAND": command},
            text=True,
            capture_output=True,
            timeout=20,
        )
        if result.returncode != 0:
            sys.stderr.write(result.stdout)
            sys.stderr.write(result.stderr)
            return result.returncode
        coverage["library"].append(
            {
                "artifact_path": artifact_rel,
                "artifact_sha256": _sha256(artifact_root / artifact_rel),
                "capability_id": CAPABILITY_ID,
                "case": case_name,
                "command": command,
                "eval_gate_binding": binding,
                "result": "pass",
                "testcase": f"id165::{case_name}",
            }
        )

    manifest_path = artifact_root / "manifest.draft.json"
    crash_artifact = _load_fixture(
        artifact_root / "artifacts" / "library-abrupt_crash_before_response.json"
    )
    crash_outcome = str(crash_artifact.get("observations", {}).get("outcome", "missing"))
    full_durability_ready = False

    manifest = {
        "version": "feature-acceptance-manifest/v1",
        "feature_id": FEATURE_ID,
        "capability_id": CAPABILITY_ID,
        "tenant_id": tenant_a,
        "suite": SUITE,
        "completed_at": datetime.now(UTC).isoformat(),
        "metrics": {
            "pass": full_durability_ready,
            "full_durability_ready": full_durability_ready,
            "crash_window_outcome": crash_outcome,
        },
        "coverage": coverage,
        "corpus": {
            "id": CORPUS_ID,
            "revision": CORPUS_REVISION,
            "path": str(corpus_dir),
        },
        "draft_status": "hold_pending_root_freeze",
        "evidence_path": str(manifest_path),
        "observed_binding": binding,
        "metadata": {
            "database_scope_for_authorized_publication": DB_SCOPE,
            "database_url_env": args.database_url_env,
            "fixture_json": str(args.fixture_json) if args.fixture_json else None,
            "tenant_b": tenant_b,
            "effective_registry_requirements": registry_requirements,
            "notes": [
                "Generated from current RAGConfig() and build_eval_gate_binding; hashes are not hand-replaced.",
                "No SQL table, service, provider, or dependency proof is claimed.",
                "Tenant isolation claim is caller-supplied directory isolation only, not membership auth or RLS.",
                "Abrupt handler-entry crash window is explicit evidence; do not accept full durability while delivery semantics remain under contract review.",
                "Crash-window restart currently returns an indeterminate response without handler repeat; this is not an exactly-once delivery proof for poller crashes.",
            ],
        },
    }
    _write_json(manifest_path, manifest)

    artifact_rel_root = _rel(artifact_root)
    manifest_rel = _rel(manifest_path)
    generate_cmd = (
        f"UV_CACHE_DIR={UV_CACHE_DIR} uv run --no-sync python "
        f"{artifact_rel_root}/generate_manifest_draft.py --fixture-json {args.fixture_json}"
    )
    validate_cmd = (
        f'DATABASE_URL="${args.database_url_env}" UV_CACHE_DIR={UV_CACHE_DIR} '
        f"uv run --no-sync thr eval --acceptance-manifest {manifest_rel} "
        f"--artifact-root {artifact_rel_root} --tenant {tenant_a} --json "
        f"--output {artifact_rel_root}/import-validation.json"
    )
    publish_cmd = (
        f'DATABASE_URL="${args.database_url_env}" UV_CACHE_DIR={UV_CACHE_DIR} '
        f"uv run --no-sync thr eval --acceptance-manifest {manifest_rel} "
        f"--artifact-root {artifact_rel_root} --tenant {tenant_a} --persist-acceptance --json "
        f"--output {artifact_rel_root}/publish-result.json"
    )
    _write_json(
        artifact_root / "reexecution-command.json",
        {
            "status": "draft_hold_pending_root_freeze",
            "freeze_required_before_formal_reexecution": True,
            "publication_requires_explicit_root_authorization": True,
            "fixture_json": str(args.fixture_json) if args.fixture_json else None,
            "tenant_a": tenant_a,
            "tenant_b": tenant_b,
            "database_scope": DB_SCOPE,
            "database_url_env": args.database_url_env,
            "generate_manifest_draft": generate_cmd,
            "validate_cli_dry_run_no_db_write": validate_cmd,
            "publish_after_authorization": publish_cmd,
            "artifacts": sorted(path.name for path in (artifact_root / "artifacts").glob("*.json")),
        },
    )
    print(json.dumps({"status": "draft_generated", "manifest": str(manifest_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
