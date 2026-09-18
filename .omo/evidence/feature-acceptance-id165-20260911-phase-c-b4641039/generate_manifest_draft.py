#!/usr/bin/env python3
"""Generate Phase B ID165 draft manifest and, after freeze, execute artifacts.

Default mode is prepare-only and does not execute acceptance cases. Use
--execute after root announces the frozen revision to regenerate binding from
current RAGConfig(), run the public acceptance cases, and populate artifact
hashes for CLI importer review.
"""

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
DEFAULT_FIXTURE_JSON = Path("/mnt/nvme1tb/.thr-completion-resume-20260911/fixtures/real-flow-credentials.json")
CORPUS_ID = "feature-acceptance-id165-ipc-corpus-phase-b"
CORPUS_REVISION = "pending-root-freeze-phase-b-public-receipt-ack"
SUITE = "feature_acceptance_id165_filesystem_ipc_phase_b"
CASES = (
    "valid_input",
    "invalid_input",
    "tenant_a_b",
    "durable_restart",
    "consumer_crash_before_ack",
    "ack_marker_survives_stale_receipt",
    "abrupt_crash_before_response",
    "legacy_poll_non_durable",
)
UV_CACHE_DIR = "/mnt/nvme1tb/.thr-completion-tmp-20260907/uv-cache"
DB_URL_ENV = "THR_ACCEPTANCE_DB_URL"
DB_SCOPE = "127.0.0.1:55439/thr_completion"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return data


def _load_fixture(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return _load_json(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    return str(path.relative_to(Path.cwd()))


def _feature_record(feature_id: int) -> dict[str, Any]:
    matches = [record for record in feature_completion_records() if record.get("feature_id") == feature_id]
    if len(matches) != 1:
        raise AssertionError(f"expected exactly one feature record for {feature_id}, got {len(matches)}")
    return dict(matches[0])


def _registry_acceptance_requirements(feature_record: dict[str, Any]) -> dict[str, Any]:
    requirements = dict(feature_record.get("acceptance_requirements") or {})
    return {
        "declared_interfaces": list(feature_record.get("declared_interfaces") or []),
        "dependencies": list(requirements.get("dependencies") or feature_record.get("dependencies") or []),
        "required_cases": list(CASES),
        "requires_abrupt_crash_window_case": True,
        "requires_consumer_crash_before_ack_case": True,
        "requires_durable_restart": bool(feature_record.get("requires_durable_restart")),
        "runtime_flags": list(requirements.get("runtime_flags") or feature_record.get("runtime_flags") or []),
        "storage_resources": list(requirements.get("storage_resources") or (feature_record.get("storage_impact") or {}).get("resources") or []),
        "storage_tables": list(requirements.get("storage_tables") or (feature_record.get("storage_impact") or {}).get("tables") or []),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tenant-a", default="")
    parser.add_argument("--tenant-b", default="")
    parser.add_argument("--fixture-json", type=Path, default=DEFAULT_FIXTURE_JSON)
    parser.add_argument("--database-url-env", default=DB_URL_ENV)
    parser.add_argument("--execute", action="store_true", help="Run public acceptance cases and populate artifact hashes after root freeze.")
    parser.add_argument("--source-revision", default="PENDING_ROOT_FREEZE")
    parser.add_argument("--schema-revision", default="abcb6f126eac002de583ad23943e272c042b6ca4ffbe15d458eab92d3afaed34")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    artifact_root = Path(__file__).resolve().parent
    fixture = _load_fixture(args.fixture_json)
    tenant_a = args.tenant_a or str(fixture.get("tenant_a") or DEFAULT_TENANT_A)
    tenant_b = args.tenant_b or str(fixture.get("tenant_b") or DEFAULT_TENANT_B)

    corpus_dir = artifact_root / "corpus"
    corpus_file = corpus_dir / "corpus.json"
    _write_json(
        corpus_file,
        {
            "id": CORPUS_ID,
            "notes": "Synthetic local IPC corpus; no providers, services, database writes, or network.",
            "revision": CORPUS_REVISION,
            "tenant_a": tenant_a,
            "tenant_b": tenant_b,
        },
    )

    feature_record = _feature_record(FEATURE_ID)
    registry_requirements = _registry_acceptance_requirements(feature_record)
    config = RAGConfig()
    binding = build_eval_gate_binding(config=config, tenant_id=tenant_a, corpus_id=CORPUS_ID, corpus_revision=CORPUS_REVISION, corpus_dir=corpus_dir).to_dict()
    binding_path = artifact_root / "binding.draft.json"
    _write_json(binding_path, binding)

    coverage: dict[str, list[dict[str, Any]]] = {"library": []}
    env = {**dict(os.environ), "THR_ACCEPTANCE_TENANT_A": tenant_a, "THR_ACCEPTANCE_TENANT_B": tenant_b}
    for case_name in CASES:
        artifact_rel = f"artifacts/library-{case_name}.json"
        command = (
            f'DATABASE_URL="${args.database_url_env}" THR_ACCEPTANCE_TENANT_A={tenant_a} THR_ACCEPTANCE_TENANT_B={tenant_b} '
            f"UV_CACHE_DIR={UV_CACHE_DIR} uv run --no-sync python {_rel(artifact_root)}/run_ipc_acceptance.py "
            f"--case {case_name} --artifact-output {_rel(artifact_root / artifact_rel)} --binding-json {_rel(binding_path)}"
        )
        entry: dict[str, Any] = {
            "artifact_path": artifact_rel,
            "capability_id": CAPABILITY_ID,
            "case": case_name,
            "command": command,
            "eval_gate_binding": binding,
            "testcase": f"id165::{case_name}",
        }
        if args.execute:
            result = subprocess.run(
                [sys.executable, str(artifact_root / "run_ipc_acceptance.py"), "--case", case_name, "--artifact-output", str(artifact_root / artifact_rel), "--binding-json", str(binding_path)],
                check=False,
                env={**env, "THR_ACCEPTANCE_COMMAND": command},
                text=True,
                capture_output=True,
                timeout=30,
            )
            if result.returncode != 0:
                sys.stderr.write(result.stdout)
                sys.stderr.write(result.stderr)
                return result.returncode
            entry["artifact_sha256"] = _sha256(artifact_root / artifact_rel)
            entry["result"] = "pass"
        else:
            entry["result"] = "pending_root_freeze_execution"
        coverage["library"].append(entry)

    artifact_rel_root = _rel(artifact_root)
    manifest_path = artifact_root / "manifest.draft.json"
    manifest_rel = _rel(manifest_path)
    generate_prepare_cmd = f"UV_CACHE_DIR={UV_CACHE_DIR} uv run --no-sync python {artifact_rel_root}/generate_manifest_draft.py --fixture-json {args.fixture_json}"
    generate_execute_cmd = f'DATABASE_URL="${args.database_url_env}" UV_CACHE_DIR={UV_CACHE_DIR} uv run --no-sync python {artifact_rel_root}/generate_manifest_draft.py --execute --source-revision <ROOT_FREEZE_CODE_SHA256> --fixture-json {args.fixture_json}'
    validate_cmd = f'DATABASE_URL="${args.database_url_env}" UV_CACHE_DIR={UV_CACHE_DIR} uv run --no-sync thr eval --acceptance-manifest {manifest_rel} --artifact-root {artifact_rel_root} --tenant {tenant_a} --json --output {artifact_rel_root}/import-validation.json'
    publish_cmd = f'DATABASE_URL="${args.database_url_env}" UV_CACHE_DIR={UV_CACHE_DIR} uv run --no-sync thr eval --acceptance-manifest {manifest_rel} --artifact-root {artifact_rel_root} --tenant {tenant_a} --persist-acceptance --json --output {artifact_rel_root}/publish-result.json'

    manifest = {
        "version": "feature-acceptance-manifest/v1",
        "feature_id": FEATURE_ID,
        "capability_id": CAPABILITY_ID,
        "tenant_id": tenant_a,
        "suite": SUITE,
        "completed_at": datetime.now(UTC).isoformat(),
        "source_revision": args.source_revision,
        "schema_revision": args.schema_revision,
        "metrics": {
            "pass": bool(args.execute),
            "durable_receipt_ack_contract_ready": bool(args.execute),
            "consumer_crash_before_ack_gap_closed": bool(args.execute),
            "publication_ready": bool(args.execute),
            "draft_pending_root_freeze": not args.execute,
        },
        "coverage": coverage,
        "corpus": {"id": CORPUS_ID, "revision": CORPUS_REVISION, "path": str(corpus_dir)},
        "draft_status": "executed_not_published" if args.execute else "prepared_pending_root_freeze_execution",
        "evidence_path": str(manifest_path),
        "observed_binding": binding,
        "metadata": {
            "database_scope_for_authorized_publication": DB_SCOPE,
            "database_url_env": args.database_url_env,
            "fixture_json": str(args.fixture_json) if args.fixture_json else None,
            "tenant_b": tenant_b,
            "effective_registry_requirements": registry_requirements,
            "prepared_commands": {
                "generate_prepare_only": generate_prepare_cmd,
                "generate_and_execute_after_freeze": generate_execute_cmd,
                "validate_cli_dry_run_no_db_write_after_authorization": validate_cmd,
                "publish_after_explicit_authorization": publish_cmd,
            },
            "scope_notes": [
                "Generated from actual RAGConfig() and build_eval_gate_binding at generation time; no binding hash replacement by hand.",
                "Acceptance runner uses public IPCWorker APIs for runtime proof: send_command, run_loop, read_response_receipts, ack_response, and legacy poll_responses compatibility.",
                "Tenant isolation claim is caller-supplied separate filesystem directories only, not tenant membership authorization or database RLS.",
                "No runtime flags, providers, services, dependencies, SQL storage tables, or arbitrary exactly-once side effects are claimed.",
                "poll_responses remains a backward-compatible destructive API and is explicitly non-durable for consumer crashes.",
            ],
        },
    }
    _write_json(manifest_path, manifest)
    _write_json(
        artifact_root / "reexecution-command.json",
        {
            "status": manifest["draft_status"],
            "source_revision": args.source_revision,
            "schema_revision": args.schema_revision,
            "tenant_a": tenant_a,
            "tenant_b": tenant_b,
            "fixture_json": str(args.fixture_json) if args.fixture_json else None,
            "artifact_files": [entry["artifact_path"] for entry in coverage["library"]],
            "commands": manifest["metadata"]["prepared_commands"],
            "publication_status": "not_published",
        },
    )
    _write_json(
        artifact_root / "draft-status.json",
        {
            "status": manifest["draft_status"],
            "reason": "waiting_for_root_new_freeze_revision_and_publication_authorization",
            "publication_status": "not_published",
            "metrics_pass": manifest["metrics"]["pass"],
            "tenant_a": tenant_a,
            "tenant_b": tenant_b,
        },
    )
    print(json.dumps({"status": manifest["draft_status"], "manifest": str(manifest_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
