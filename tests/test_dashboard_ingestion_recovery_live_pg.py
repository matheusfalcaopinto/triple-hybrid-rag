from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import asyncpg
import pytest

_RUNTIME_DSN_ENV = "DASHBOARD_RECOVERY_RUNTIME_DSN"
_IDENTITY_DSN_ENV = "DASHBOARD_RECOVERY_IDENTITY_DSN"
_MAIN_PATH_ENV = "DASHBOARD_RECOVERY_MAIN_PATH"
_CANDIDATE_ROOT_ENV = "DASHBOARD_RECOVERY_CANDIDATE_ROOT"
_STORAGE_ENV = "THR_DASHBOARD_DOCUMENT_STORAGE_DIR"
_EXPECTED_DATABASE_ENV = "DASHBOARD_RECOVERY_EXPECTED_DATABASE"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_UNAVAILABLE_OR_UNVERIFIABLE_UPLOAD_ERROR = (
    "Recovered dashboard ingestion job has unavailable or unverifiable durable upload"
)


_RECOVERY_CONTENT_CLEANUP_TABLES = (
    "public.rag_answer_citations",
    "public.rag_claim_links",
    "public.rag_claim_chains",
    "public.rag_candidate_facts",
    "public.rag_claims",
    "public.rag_entity_mentions",
    "public.rag_relations",
    "public.rag_entities",
    "public.rag_evidence_links",
    "public.rag_embedding_artifacts",
    "public.rag_chunk_artifacts",
    "public.rag_page_artifacts",
    "public.rag_chunk_occurrences",
    "public.rag_child_chunks",
    "public.rag_parent_chunks",
    "public.rag_document_receipts",
    "public.rag_document_collections",
    "public.rag_document_sources",
    "public.rag_documents",
    "public.rag_query_traces",
    "public.rag_audit_events",
    "public.rag_runtime_config_overrides",
    "public.rag_provider_readiness_snapshots",
    "public.rag_llm_provider_profiles",
    "public.rag_eval_gates",
    "public.rag_eval_runs",
    "public.rag_workflow_jobs",
    "public.rag_session_state",
    "public.rag_dashboard_feedback",
    "public.rag_ontology_suggestions",
    "public.rag_temporal_memory",
    "public.rag_corpus_revisions",
    "public.rag_code_edges",
    "public.rag_code_symbols",
    "public.rag_code_modules",
    "public.rag_code_files",
    "public.rag_analytics_runs",
    "public.rag_rate_limit_buckets",
    "public.graph_write_queue",
    "thr_langgraph.checkpoint_writes",
    "thr_langgraph.checkpoint_blobs",
    "thr_langgraph.checkpoints",
)


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is required for dashboard ingestion recovery live PostgreSQL proof")
    return value


def _guarded_dsn(name: str) -> str:
    dsn = _required_env(name)
    expected_database = os.environ.get(_EXPECTED_DATABASE_ENV)
    if not expected_database:
        pytest.fail(f"set {_EXPECTED_DATABASE_ENV} to the expected scratch database name")
    parsed = urlparse(dsn)
    if parsed.hostname not in _LOOPBACK_HOSTS:
        pytest.fail(f"{name} must point at loopback PostgreSQL for recovery live proof")
    database = parsed.path.lstrip("/")
    if database != expected_database:
        pytest.fail(
            f"{name} database {database!r} does not match "
            f"{_EXPECTED_DATABASE_ENV}={expected_database!r}"
        )
    return dsn


def _runtime_dsn() -> str:
    return _guarded_dsn(_RUNTIME_DSN_ENV)


def _identity_dsn() -> str:
    return _guarded_dsn(_IDENTITY_DSN_ENV)


def _main_path() -> Path:
    value = os.environ.get(_MAIN_PATH_ENV)
    if value:
        path = Path(value)
    else:
        root = os.environ.get(_CANDIDATE_ROOT_ENV)
        if root:
            path = Path(root) / "dashboard" / "backend" / "main.py"
        else:
            path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    if not path.exists():
        pytest.skip(f"dashboard main path is unavailable: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _recoverable_upload(
    data: dict[str, Any], job_id: str, content: str = "durable upload"
) -> tuple[str, dict[str, str]]:
    file_name = job_id + ".txt"
    path = data["storage"] / file_name
    path.write_text(content, encoding="utf-8")
    return file_name, {
        "durable_file_path": str(path),
        "canonical_source_uri": str(path),
        "file_sha256": _sha256(path),
    }


async def _connect(dsn: str) -> asyncpg.Connection:
    try:
        return await asyncpg.connect(dsn, timeout=5)
    except (OSError, asyncpg.PostgresError) as exc:
        pytest.fail(f"configured synthetic PostgreSQL unavailable: {type(exc).__name__}: {exc}")


async def _set_tenant(conn: asyncpg.Connection, tenant_id: str) -> None:
    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)


async def _provision_tenant(identity_dsn: str, tenant_id: str) -> None:
    conn = await _connect(identity_dsn)
    try:
        await conn.execute(
            """
            INSERT INTO rag_tenants (id, display_name, is_active)
            VALUES ($1, $2, true)
            ON CONFLICT (id) DO UPDATE SET is_active = true, display_name = EXCLUDED.display_name
            """,
            tenant_id,
            f"Dashboard recovery {tenant_id}",
        )
    finally:
        await conn.close()


async def _delete_tenants(identity_dsn: str, tenants: list[str]) -> None:
    conn = await _connect(identity_dsn)
    try:
        await conn.execute("DELETE FROM rag_tenants WHERE id = ANY($1::text[])", tenants)
    finally:
        await conn.close()


async def _insert_job(
    runtime_dsn: str,
    *,
    tenant_id: str,
    job_id: str,
    file_name: str,
    status: str = "pending",
    result: dict[str, Any] | None = None,
    lease_owner: str | None = None,
    lease_expires_sql: str | None = None,
) -> None:
    conn = await _connect(runtime_dsn)
    try:
        async with conn.transaction():
            await _set_tenant(conn, tenant_id)
            await conn.execute(
                f"""
                INSERT INTO rag_workflow_jobs (
                    job_id, tenant_id, workflow_name, status, active_step,
                    completed_steps, payload, metadata, attempts, error,
                    max_attempts, idempotency_key, lease_owner, lease_expires_at,
                    last_heartbeat_at, checkpoint_version
                )
                VALUES (
                    $1, $2, 'dashboard_ingestion', $3, NULL,
                    '[]'::jsonb, $4::jsonb, $5::jsonb, '{{}}'::jsonb, NULL,
                    3, $6, $7, {lease_expires_sql or "NULL"}, NULL, 0
                )
                ON CONFLICT (tenant_id, job_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    payload = EXCLUDED.payload,
                    metadata = EXCLUDED.metadata,
                    idempotency_key = EXCLUDED.idempotency_key,
                    lease_owner = EXCLUDED.lease_owner,
                    lease_expires_at = EXCLUDED.lease_expires_at,
                    error = NULL,
                    checkpoint_version = 0,
                    updated_at = TIMEZONE('utc', NOW())
                """,
                job_id,
                tenant_id,
                status,
                json.dumps({"file_name": file_name, "file_type": "text"}),
                json.dumps({"progress": 0.0, "stages": [], "result": result or {}}),
                f"dashboard-ingestion:{tenant_id}:{job_id}:{file_name}",
                lease_owner,
            )
    finally:
        await conn.close()


async def _job_row(runtime_dsn: str, *, tenant_id: str, job_id: str) -> dict[str, Any] | None:
    conn = await _connect(runtime_dsn)
    try:
        async with conn.transaction():
            await _set_tenant(conn, tenant_id)
            row = await conn.fetchrow(
                """
                SELECT status, error, lease_owner, lease_expires_at, last_heartbeat_at,
                       checkpoint_version, metadata
                FROM rag_workflow_jobs
                WHERE tenant_id = $1 AND job_id = $2 AND workflow_name = 'dashboard_ingestion'
                """,
                tenant_id,
                job_id,
            )
            if row is None:
                return None
            item = dict(row)
            if isinstance(item.get("metadata"), str):
                item["metadata"] = json.loads(item["metadata"])
            return item
    finally:
        await conn.close()


async def _expire_job_lease(runtime_dsn: str, *, tenant_id: str, job_id: str) -> None:
    conn = await _connect(runtime_dsn)
    try:
        async with conn.transaction():
            await _set_tenant(conn, tenant_id)
            await conn.execute(
                """
                UPDATE rag_workflow_jobs
                SET lease_expires_at = TIMEZONE('utc', NOW()) - INTERVAL '1 second'
                WHERE tenant_id = $1 AND job_id = $2 AND workflow_name = 'dashboard_ingestion'
                """,
                tenant_id,
                job_id,
            )
    finally:
        await conn.close()


async def _cleanup(
    runtime_dsn: str, identity_dsn: str, *, tenants: list[str], job_prefix: str
) -> None:
    if not re.fullmatch(r"dash-recovery-[0-9a-f]{12}", job_prefix):
        raise ValueError("Cleanup requires a generated dashboard recovery fixture namespace")
    if not tenants or any(tenant != f"{job_prefix}-tenant" for tenant in tenants):
        raise ValueError("Cleanup requires the exact generated dashboard recovery tenant")
    runtime = await _connect(runtime_dsn)
    try:
        for tenant_id in tenants:
            async with runtime.transaction():
                await _set_tenant(runtime, tenant_id)
                for table in _RECOVERY_CONTENT_CLEANUP_TABLES:
                    await runtime.execute(f"DELETE FROM {table} WHERE tenant_id = $1", tenant_id)
    finally:
        await runtime.close()
    await _delete_tenants(identity_dsn, tenants)


@pytest.fixture()
def recovery_db(tmp_path: Path) -> Iterator[dict[str, Any]]:
    runtime_dsn = _runtime_dsn()
    identity_dsn = _identity_dsn()
    main_path = _main_path()
    unique = f"dash-recovery-{uuid.uuid4().hex[:12]}"
    tenant = unique + "-tenant"
    data: dict[str, Any] = {
        "runtime_dsn": runtime_dsn,
        "identity_dsn": identity_dsn,
        "main_path": main_path,
        "candidate_root": os.environ.get(_CANDIDATE_ROOT_ENV, str(main_path.parents[2])),
        "tenant": tenant,
        "job_prefix": unique,
        "storage": tmp_path / "documents",
        "events": tmp_path / "events",
    }
    data["storage"].mkdir(parents=True, exist_ok=True)
    data["events"].mkdir(parents=True, exist_ok=True)

    async def setup() -> None:
        await _provision_tenant(identity_dsn, tenant)

    asyncio.run(setup())
    try:
        yield data
    finally:
        asyncio.run(
            _cleanup(
                runtime_dsn,
                identity_dsn,
                tenants=[tenant],
                job_prefix=unique,
            )
        )


def _worker_env(
    data: dict[str, Any],
    *,
    owner: str,
    ttl: float = 0.4,
    poll: float = 0.05,
    force_lease_loss: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    candidate_root = str(data["candidate_root"])
    env.update(
        {
            "DASHBOARD_RECOVERY_MAIN_PATH": str(data["main_path"]),
            "DASHBOARD_RECOVERY_CANDIDATE_ROOT": candidate_root,
            "DASHBOARD_RECOVERY_LEASE_OWNER": owner,
            "DASHBOARD_RECOVERY_TENANT": data["tenant"],
            "DASHBOARD_RECOVERY_EVENTS": str(data["events"]),
            "THR_DASHBOARD_INGESTION_RECOVERY_TENANTS": data["tenant"],
            "THR_DASHBOARD_INGESTION_LEASE_TTL_SECONDS": str(ttl),
            "THR_DASHBOARD_INGESTION_HEARTBEAT_INTERVAL_SECONDS": "0.05",
            "THR_DASHBOARD_INGESTION_RECOVERY_POLL_SECONDS": str(poll),
            "DATABASE_URL": data["runtime_dsn"],
            "THR_AUTH_DATABASE_URL": data["identity_dsn"],
            _STORAGE_ENV: str(data["storage"]),
            "DASHBOARD_RECOVERY_FORCE_LEASE_LOSS": "1" if force_lease_loss else "0",
            "PYTHONPATH": os.pathsep.join(
                [
                    str(Path(candidate_root) / "src"),
                    candidate_root,
                    env.get("PYTHONPATH", ""),
                ]
            ),
        }
    )
    return env


_WORKER_SCRIPT = r'''
import asyncio
import importlib.util
import json
import os
import sys
import time
import uuid
from pathlib import Path

candidate_root = os.environ.get("DASHBOARD_RECOVERY_CANDIDATE_ROOT")
if candidate_root:
    sys.path = [entry for entry in sys.path if entry != candidate_root]
    sys.path.insert(0, candidate_root)
for module_name_to_clear in list(sys.modules):
    if module_name_to_clear == "dashboard" or module_name_to_clear.startswith("dashboard."):
        del sys.modules[module_name_to_clear]
main_path = Path(os.environ["DASHBOARD_RECOVERY_MAIN_PATH"])
module_name = "dashboard_recovery_worker_" + uuid.uuid4().hex
spec = importlib.util.spec_from_file_location(module_name, main_path)
module = importlib.util.module_from_spec(spec)
sys.modules[module_name] = module
assert spec and spec.loader
spec.loader.exec_module(module)
module.app.state.allow_header_auth_fallback = False
module.app.state.dashboard_ingestion_recovery_enabled = True
module.app.state.dashboard_ingestion_recovery_lease_owner = os.environ["DASHBOARD_RECOVERY_LEASE_OWNER"]
module.app.state.dashboard_ingestion_recovery_tenants = [os.environ["DASHBOARD_RECOVERY_TENANT"]]
module.app.state.dashboard_ingestion_lease_ttl_seconds = float(os.environ.get("THR_DASHBOARD_INGESTION_LEASE_TTL_SECONDS", "0.4"))
module.app.state.dashboard_ingestion_heartbeat_interval_seconds = float(os.environ.get("THR_DASHBOARD_INGESTION_HEARTBEAT_INTERVAL_SECONDS", "0.05"))
module.app.state.dashboard_ingestion_recovery_poll_interval_seconds = float(os.environ.get("THR_DASHBOARD_INGESTION_RECOVERY_POLL_SECONDS", "0.05"))

events = Path(os.environ["DASHBOARD_RECOVERY_EVENTS"])
tenant = os.environ["DASHBOARD_RECOVERY_TENANT"]
owner = os.environ["DASHBOARD_RECOVERY_LEASE_OWNER"]
run_seconds = float(os.environ.get("DASHBOARD_RECOVERY_RUN_SECONDS", "0.2"))
wait_seconds = float(os.environ.get("DASHBOARD_RECOVERY_WAIT_SECONDS", "2.5"))

async def fake_run_ingestion(job_id, file_path, tenant_id=module.DEFAULT_TENANT_ID, *, source_uri=None, parent_lease_owner=None):
    marker = events / f"start-{owner}-{job_id}"
    marker.write_text(json.dumps({"owner": owner, "job_id": job_id, "source_uri": source_uri}), encoding="utf-8")
    job = module.ingestion_jobs[job_id]
    job.status = "running"
    job.result = dict(job.result or {})
    job.result["observed_source_uri"] = source_uri
    job.updated_at = module.datetime.utcnow().isoformat()
    await module._persist_dashboard_ingestion_job_update(
        tenant_id, job, expected_lease_owner=parent_lease_owner
    )
    if os.environ.get("DASHBOARD_RECOVERY_FORCE_LEASE_LOSS") == "1":
        forced_owner = owner + "-replacement"
        scoped = module._content_pool_for_tenant(module._db_pool, tenant)
        async with scoped.acquire() as conn:
            await conn.execute(
                """
                UPDATE rag_workflow_jobs
                SET lease_owner = $3,
                    lease_expires_at = TIMEZONE('utc', NOW()) + INTERVAL '30 seconds',
                    checkpoint_version = checkpoint_version + 1,
                    updated_at = TIMEZONE('utc', NOW())
                WHERE tenant_id = $1 AND job_id = $2 AND workflow_name = 'dashboard_ingestion'
                """,
                tenant,
                job_id,
                forced_owner,
            )
        (events / f"lease-stolen-{owner}-{job_id}").write_text(forced_owner, encoding="utf-8")
    await asyncio.sleep(run_seconds)
    job.status = "completed"
    job.progress = 1.0
    job.result = dict(job.result or {})
    job.result["completed_by"] = owner
    job.updated_at = module.datetime.utcnow().isoformat()
    try:
        await module._persist_dashboard_ingestion_job_update(
            tenant_id, job, expected_lease_owner=parent_lease_owner
        )
    except module.DashboardIngestionLeaseLostError:
        (events / f"lease-lost-{owner}-{job_id}").write_text("denied", encoding="utf-8")
        raise
    (events / f"complete-{owner}-{job_id}").write_text("done", encoding="utf-8")

module.run_ingestion = fake_run_ingestion

async def row_status(job_id):
    if module._db_pool is None:
        return None
    scoped = module._content_pool_for_tenant(module._db_pool, tenant)
    async with scoped.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT status, lease_owner, lease_expires_at, last_heartbeat_at, metadata
            FROM rag_workflow_jobs
            WHERE tenant_id = $1 AND job_id = $2 AND workflow_name = 'dashboard_ingestion'
            """,
            tenant,
            job_id,
        )
        if row is None:
            return None
        item = dict(row)
        metadata = item.get("metadata")
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        item["metadata"] = metadata
        return item

async def main():
    job_id = os.environ["DASHBOARD_RECOVERY_JOB_ID"]
    await module.startup_event()
    deadline = time.monotonic() + wait_seconds
    try:
        while time.monotonic() < deadline:
            row = await row_status(job_id)
            if row and row.get("status") in {"completed", "failed", "cancelled"}:
                break
            await asyncio.sleep(0.05)
        active = len(
            module.ingestion_runtime.dashboard_ingestion_active_tasks(
                module._dashboard_ingestion_runtime_deps()
            )
        )
        row = await row_status(job_id)
        print("WORKER_JSON=" + json.dumps({"owner": owner, "active": active, "row": row}, default=str, sort_keys=True))
    finally:
        await module.shutdown_event()

asyncio.run(main())
'''


def _run_worker(
    data: dict[str, Any],
    *,
    job_id: str,
    owner: str,
    run_seconds: float = 0.2,
    wait_seconds: float = 2.5,
    ttl: float = 0.4,
    poll: float = 0.05,
    force_lease_loss: bool = False,
) -> dict[str, Any]:
    env = _worker_env(data, owner=owner, ttl=ttl, poll=poll, force_lease_loss=force_lease_loss)
    env.update(
        {
            "DASHBOARD_RECOVERY_JOB_ID": job_id,
            "DASHBOARD_RECOVERY_RUN_SECONDS": str(run_seconds),
            "DASHBOARD_RECOVERY_WAIT_SECONDS": str(wait_seconds),
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", _WORKER_SCRIPT],
        env=env,
        check=False,
        text=True,
        capture_output=True,
        timeout=max(5, int(wait_seconds + run_seconds + 5)),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("WORKER_JSON="):
            payload = json.loads(line.removeprefix("WORKER_JSON="))
            payload["_stdout"] = proc.stdout
            payload["_stderr"] = proc.stderr
            return payload
    raise AssertionError(f"worker subprocess did not emit result: {proc.stdout}\n{proc.stderr}")


def _start_worker(
    data: dict[str, Any],
    *,
    job_id: str,
    owner: str,
    run_seconds: float,
    wait_seconds: float,
    ttl: float = 0.4,
    poll: float = 0.05,
    force_lease_loss: bool = False,
) -> subprocess.Popen[str]:
    env = _worker_env(data, owner=owner, ttl=ttl, poll=poll, force_lease_loss=force_lease_loss)
    env.update(
        {
            "DASHBOARD_RECOVERY_JOB_ID": job_id,
            "DASHBOARD_RECOVERY_RUN_SECONDS": str(run_seconds),
            "DASHBOARD_RECOVERY_WAIT_SECONDS": str(wait_seconds),
        }
    )
    return subprocess.Popen(
        [sys.executable, "-c", _WORKER_SCRIPT],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _wait_for_marker(path: Path, *, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.05)
    raise AssertionError(f"marker was not written: {path}")


def _start_markers(data: dict[str, Any], job_id: str) -> list[Path]:
    return sorted(Path(data["events"]).glob(f"start-*-{job_id}"))


def test_startup_skips_valid_foreign_lease_then_revisits_after_expiry(
    recovery_db: dict[str, Any],
) -> None:
    job_id = recovery_db["job_prefix"] + "-foreign-expiry"
    file_name, result = _recoverable_upload(recovery_db, job_id)
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
            result=result,
            lease_owner="foreign-live-worker",
            lease_expires_sql="TIMEZONE('utc', NOW()) + INTERVAL '10 seconds'",
        )
    )

    before_expiry = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-before-expiry",
        run_seconds=0.1,
        wait_seconds=0.25,
        ttl=0.4,
    )
    assert _start_markers(recovery_db, job_id) == [], before_expiry
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["lease_owner"] == "foreign-live-worker"

    asyncio.run(
        _expire_job_lease(
            recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id
        )
    )
    after_expiry = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-after-expiry",
        run_seconds=0.1,
        wait_seconds=2.0,
        ttl=0.4,
    )
    assert len(_start_markers(recovery_db, job_id)) == 1, after_expiry
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["status"] == "completed"
    assert row["lease_owner"] is None


def test_long_recovered_job_heartbeats_beyond_ttl_and_blocks_second_worker(
    recovery_db: dict[str, Any],
) -> None:
    job_id = recovery_db["job_prefix"] + "-long-heartbeat"
    file_name, result = _recoverable_upload(recovery_db, job_id)
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
            result=result,
        )
    )

    first = _start_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-long-a",
        run_seconds=1.1,
        wait_seconds=2.5,
        ttl=0.25,
    )
    _wait_for_marker(recovery_db["events"] / f"start-dashboard-recovery-long-a-{job_id}")
    time.sleep(0.55)
    during = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert during is not None
    assert during["lease_owner"] == "dashboard-recovery-long-a"
    assert during["last_heartbeat_at"] is not None
    assert during["checkpoint_version"] >= 2

    second = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-long-b",
        run_seconds=0.1,
        wait_seconds=0.25,
        ttl=0.25,
    )
    assert len(_start_markers(recovery_db, job_id)) == 1, second

    stdout, stderr = first.communicate(timeout=8)
    assert first.returncode == 0, stderr + stdout
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["status"] == "completed"
    assert row["lease_owner"] is None


def test_killed_worker_leaves_fenced_lease_until_expiry_then_restart_resumes(
    recovery_db: dict[str, Any],
) -> None:
    job_id = recovery_db["job_prefix"] + "-kill-restart"
    file_name, result = _recoverable_upload(recovery_db, job_id)
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
            result=result,
        )
    )

    killed = _start_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-killed",
        run_seconds=10.0,
        wait_seconds=20.0,
        ttl=2.0,
    )
    _wait_for_marker(recovery_db["events"] / f"start-dashboard-recovery-killed-{job_id}")
    killed.kill()
    killed.communicate(timeout=3)

    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["lease_owner"] == "dashboard-recovery-killed"

    before_expiry = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-restart-too-soon",
        run_seconds=0.1,
        wait_seconds=0.2,
        ttl=0.45,
    )
    assert len(_start_markers(recovery_db, job_id)) == 1, before_expiry

    asyncio.run(
        _expire_job_lease(
            recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id
        )
    )
    restarted = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-restarted",
        run_seconds=0.1,
        wait_seconds=2.0,
        ttl=0.45,
    )
    assert len(_start_markers(recovery_db, job_id)) == 2, restarted
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["status"] == "completed"
    assert row["lease_owner"] is None


def test_two_workers_do_not_duplicate_the_same_pending_job(recovery_db: dict[str, Any]) -> None:
    job_id = recovery_db["job_prefix"] + "-two-workers"
    file_name, result = _recoverable_upload(recovery_db, job_id)
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
            result=result,
        )
    )

    first = _start_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-race-a",
        run_seconds=0.6,
        wait_seconds=2.0,
        ttl=0.4,
    )
    second = _start_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-race-b",
        run_seconds=0.6,
        wait_seconds=2.0,
        ttl=0.4,
    )
    out1, err1 = first.communicate(timeout=8)
    out2, err2 = second.communicate(timeout=8)
    assert first.returncode == 0, err1 + out1
    assert second.returncode == 0, err2 + out2
    assert len(_start_markers(recovery_db, job_id)) == 1, {"first": out1, "second": out2}
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["status"] == "completed"
    assert row["lease_owner"] is None


def test_missing_durable_file_marks_recoverable_job_failed_and_releases_lease(
    recovery_db: dict[str, Any],
) -> None:
    job_id = recovery_db["job_prefix"] + "-missing-file"
    file_name = job_id + ".txt"
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
        )
    )

    result = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-missing",
        run_seconds=0.1,
        wait_seconds=1.0,
        ttl=0.4,
    )
    assert _start_markers(recovery_db, job_id) == [], result
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["status"] == "failed", {"row": row, "result": result}
    assert row["lease_owner"] is None
    assert row["error"] == _UNAVAILABLE_OR_UNVERIFIABLE_UPLOAD_ERROR


def test_existing_file_without_hash_or_child_proof_is_not_recovered_by_filename(
    recovery_db: dict[str, Any],
) -> None:
    job_id = recovery_db["job_prefix"] + "-unproven-file"
    file_name = job_id + ".txt"
    (recovery_db["storage"] / file_name).write_text(
        "same basename is not provenance", encoding="utf-8"
    )
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
            result={"durable_file_path": str(recovery_db["storage"] / file_name)},
        )
    )

    result = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-unproven",
        run_seconds=0.1,
        wait_seconds=1.0,
        ttl=0.4,
    )
    assert _start_markers(recovery_db, job_id) == [], result
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["status"] == "failed", {"row": row, "result": result}
    assert row["error"] == _UNAVAILABLE_OR_UNVERIFIABLE_UPLOAD_ERROR


def test_checksum_mismatch_reports_unverifiable_durable_upload(
    recovery_db: dict[str, Any],
) -> None:
    job_id = recovery_db["job_prefix"] + "-checksum-mismatch"
    file_name = job_id + ".txt"
    file_path = recovery_db["storage"] / file_name
    file_path.write_text("bytes differ from recorded checksum", encoding="utf-8")
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
            result={
                "durable_file_path": str(file_path),
                "canonical_source_uri": str(file_path),
                "file_sha256": "0" * 64,
            },
        )
    )

    result = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-checksum-mismatch",
        run_seconds=0.1,
        wait_seconds=1.0,
        ttl=0.4,
    )
    assert _start_markers(recovery_db, job_id) == [], result
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["status"] == "failed", {"row": row, "result": result}
    assert row["lease_owner"] is None
    assert row["error"] == _UNAVAILABLE_OR_UNVERIFIABLE_UPLOAD_ERROR
    assert "missing" not in row["error"].lower()


async def _insert_canonical_child_source_only(
    runtime_dsn: str,
    *,
    tenant_id: str,
    parent_job_id: str,
    source_uri: str,
) -> None:
    conn = await _connect(runtime_dsn)
    try:
        async with conn.transaction():
            await _set_tenant(conn, tenant_id)
            await conn.execute(
                """
                INSERT INTO rag_workflow_jobs (
                    job_id, tenant_id, workflow_name, status, active_step,
                    completed_steps, payload, metadata, attempts, error,
                    max_attempts, idempotency_key
                )
                VALUES (
                    $1, $2, 'canonical_ingestion', 'running', NULL,
                    '[]'::jsonb, $3::jsonb, '{}'::jsonb, '{}'::jsonb, NULL,
                    3, $4
                )
                ON CONFLICT (tenant_id, job_id) DO UPDATE SET
                    payload = EXCLUDED.payload,
                    metadata = EXCLUDED.metadata,
                    updated_at = TIMEZONE('utc', NOW())
                """,
                parent_job_id + ":canonical",
                tenant_id,
                json.dumps({"source_uri": source_uri, "collection": "general"}),
                f"canonical:{tenant_id}:{parent_job_id}",
            )
    finally:
        await conn.close()


def test_hashless_file_with_matching_child_source_uri_is_not_recovered(
    recovery_db: dict[str, Any],
) -> None:
    job_id = recovery_db["job_prefix"] + "-source-only-child"
    file_name = job_id + ".txt"
    file_path = recovery_db["storage"] / file_name
    file_path.write_text("source uri alone is not content proof", encoding="utf-8")
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
            result={"durable_file_path": str(file_path)},
        )
    )
    asyncio.run(
        _insert_canonical_child_source_only(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            parent_job_id=job_id,
            source_uri=str(file_path),
        )
    )

    result = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-source-only",
        run_seconds=0.1,
        wait_seconds=1.0,
        ttl=0.4,
    )
    assert _start_markers(recovery_db, job_id) == [], result
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["status"] == "failed", {"row": row, "result": result}
    assert row["error"] == _UNAVAILABLE_OR_UNVERIFIABLE_UPLOAD_ERROR


def test_stale_limit_window_does_not_starve_pending_job_behind_active_leases(
    recovery_db: dict[str, Any],
) -> None:
    owner = "dashboard-recovery-starvation"
    for index in range(50):
        active_id = f"{recovery_db['job_prefix']}-active-{index:02d}"
        asyncio.run(
            _insert_job(
                recovery_db["runtime_dsn"],
                tenant_id=recovery_db["tenant"],
                job_id=active_id,
                file_name=active_id + ".txt",
                status="running",
                lease_owner=owner,
                lease_expires_sql="TIMEZONE('utc', NOW()) + INTERVAL '30 seconds'",
            )
        )
    job_id = recovery_db["job_prefix"] + "-after-active-window"
    file_name, result = _recoverable_upload(recovery_db, job_id)
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
            result=result,
        )
    )

    worker = _run_worker(
        recovery_db,
        job_id=job_id,
        owner=owner,
        run_seconds=0.1,
        wait_seconds=2.0,
        ttl=0.4,
    )
    assert len(_start_markers(recovery_db, job_id)) == 1, worker
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["status"] == "completed"


def test_old_worker_cannot_persist_after_forced_parent_lease_transfer(
    recovery_db: dict[str, Any],
) -> None:
    job_id = recovery_db["job_prefix"] + "-lease-transfer"
    file_name, result = _recoverable_upload(recovery_db, job_id)
    asyncio.run(
        _insert_job(
            recovery_db["runtime_dsn"],
            tenant_id=recovery_db["tenant"],
            job_id=job_id,
            file_name=file_name,
            result=result,
        )
    )

    worker = _run_worker(
        recovery_db,
        job_id=job_id,
        owner="dashboard-recovery-old-owner",
        run_seconds=0.01,
        wait_seconds=1.0,
        ttl=0.4,
        force_lease_loss=True,
    )
    assert (
        recovery_db["events"] / f"lease-stolen-dashboard-recovery-old-owner-{job_id}"
    ).exists(), worker
    assert (recovery_db["events"] / f"lease-lost-dashboard-recovery-old-owner-{job_id}").exists(), (
        worker
    )
    assert not (recovery_db["events"] / f"complete-dashboard-recovery-old-owner-{job_id}").exists()
    row = asyncio.run(
        _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    )
    assert row is not None
    assert row["lease_owner"] == "dashboard-recovery-old-owner-replacement"
    assert row["status"] == "running"
    result_metadata = (row["metadata"] or {}).get("result") or {}
    assert result_metadata.get("completed_by") is None


@pytest.mark.asyncio
async def test_expired_parent_lease_owner_cannot_persist_completion(
    recovery_db: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = recovery_db["job_prefix"] + "-expired-owner"
    owner = "dashboard-recovery-expired-owner"
    file_name, result = _recoverable_upload(recovery_db, job_id)
    await _insert_job(
        recovery_db["runtime_dsn"],
        tenant_id=recovery_db["tenant"],
        job_id=job_id,
        file_name=file_name,
        status="running",
        result=result,
        lease_owner=owner,
        lease_expires_sql="TIMEZONE('utc', NOW()) - INTERVAL '1 second'",
    )

    module = _load_main_for_direct_use(recovery_db, monkeypatch)
    pool = await asyncpg.create_pool(recovery_db["runtime_dsn"], min_size=1, max_size=2, timeout=5)
    try:
        module._db_pool = pool
        job = module.IngestionJob(
            job_id=job_id,
            tenant_id=recovery_db["tenant"],
            status="completed",
            file_name=file_name,
            file_type="text",
            progress=1.0,
            stages=[],
            result={"completed_by": owner, **result},
            created_at=module.datetime.utcnow().isoformat(),
            updated_at=module.datetime.utcnow().isoformat(),
        )
        module.ingestion_jobs[job_id] = job
        with pytest.raises(module.DashboardIngestionLeaseLostError):
            await module._persist_dashboard_ingestion_job_update(
                recovery_db["tenant"], job, expected_lease_owner=owner
            )
    finally:
        await pool.close()
        module._db_pool = None

    row = await _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    assert row is not None
    assert row["status"] == "running"
    assert row["lease_owner"] == owner
    result_metadata = (row["metadata"] or {}).get("result") or {}
    assert result_metadata.get("completed_by") is None


class _FakeEmbedder:
    provider = "test"
    model = "fake-embedding"
    model_revision = "v1"
    dimensions = 1024
    storage_dimensions = 1024

    async def embed_texts(
        self, texts: list[str], *, raise_on_error: bool = False
    ) -> list[list[float]]:
        return [[0.001] * self.dimensions for _ in texts]


async def _job_identity_rows(
    runtime_dsn: str, *, tenant_id: str, parent_job_id: str
) -> list[dict[str, Any]]:
    conn = await _connect(runtime_dsn)
    try:
        async with conn.transaction():
            await _set_tenant(conn, tenant_id)
            rows = await conn.fetch(
                """
                SELECT job_id, workflow_name, status, payload, metadata, error
                FROM rag_workflow_jobs
                WHERE tenant_id = $1 AND job_id = ANY($2::text[])
                ORDER BY job_id
                """,
                tenant_id,
                [parent_job_id, parent_job_id + ":canonical"],
            )
            normalized = []
            for row in rows:
                item = dict(row)
                for key in ("payload", "metadata"):
                    if isinstance(item.get(key), str):
                        item[key] = json.loads(item[key])
                normalized.append(item)
            return normalized
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_dashboard_run_ingestion_uses_stable_canonical_child_job_with_real_service(
    recovery_db: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from triple_hybrid_rag.ingestion import ingest as ingest_module

    monkeypatch.setattr(ingest_module, "get_embedder", lambda _config: _FakeEmbedder())
    parent_job_id = recovery_db["job_prefix"] + "-parent"
    durable_file = recovery_db["storage"] / f"{parent_job_id}.txt"
    legacy_source_uri = str(recovery_db["storage"] / "legacy-temp-source.txt")
    durable_file.write_text(
        "This is a synthetic dashboard ingestion recovery document. " * 8,
        encoding="utf-8",
    )

    module = _load_main_for_direct_use(recovery_db, monkeypatch)
    pool = await asyncpg.create_pool(recovery_db["runtime_dsn"], min_size=1, max_size=2, timeout=5)
    try:
        module._db_pool = pool
        parent_job = module.IngestionJob(
            job_id=parent_job_id,
            tenant_id=recovery_db["tenant"],
            status="pending",
            file_name=durable_file.name,
            file_type="text",
            progress=0.0,
            stages=[],
            result={
                "durable_file_path": str(durable_file),
                "canonical_source_uri": legacy_source_uri,
                "file_sha256": _sha256(durable_file),
            },
            created_at=module.datetime.utcnow().isoformat(),
            updated_at=module.datetime.utcnow().isoformat(),
        )
        module.ingestion_jobs[parent_job_id] = parent_job
        scoped_pool = module._content_pool_for_tenant(pool, recovery_db["tenant"])
        await module._persist_dashboard_ingestion_job(
            scoped_pool,
            tenant_id=recovery_db["tenant"],
            job=parent_job,
        )

        await module.run_ingestion(parent_job_id, durable_file, tenant_id=recovery_db["tenant"])
        await module.run_ingestion(parent_job_id, durable_file, tenant_id=recovery_db["tenant"])
    finally:
        await pool.close()
        module._db_pool = None

    rows = await _job_identity_rows(
        recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], parent_job_id=parent_job_id
    )
    by_name = {row["workflow_name"]: row for row in rows}
    assert set(by_name) == {"dashboard_ingestion", "canonical_ingestion"}
    assert by_name["dashboard_ingestion"]["job_id"] == parent_job_id
    assert (
        by_name["dashboard_ingestion"]["metadata"]["canonical_child_job_id"]
        == parent_job_id + ":canonical"
    )
    assert by_name["canonical_ingestion"]["job_id"] == parent_job_id + ":canonical"
    assert by_name["canonical_ingestion"]["payload"]["source_uri"] == legacy_source_uri
    assert by_name["canonical_ingestion"]["payload"]["collection"] == "general"
    assert by_name["dashboard_ingestion"]["status"] in {"completed", "failed"}
    assert (
        by_name["dashboard_ingestion"]["error"]
        != "Ingestion job cannot be reused for a different tenant or source"
    )


def _load_main_for_direct_use(data: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("DATABASE_URL", data["runtime_dsn"])
    monkeypatch.setenv("THR_AUTH_DATABASE_URL", data["identity_dsn"])
    monkeypatch.setenv(_STORAGE_ENV, str(data["storage"]))
    from triple_hybrid_rag.config import get_settings, reset_settings

    reset_settings()
    try:
        get_settings.cache_clear()
    except AttributeError:
        pass
    import importlib.util

    candidate_root = str(data["candidate_root"])
    sys.path = [entry for entry in sys.path if entry != candidate_root]
    sys.path.insert(0, candidate_root)
    for module_name_to_clear in list(sys.modules):
        if module_name_to_clear == "dashboard" or module_name_to_clear.startswith("dashboard."):
            del sys.modules[module_name_to_clear]

    module_name = f"dashboard_recovery_direct_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, data["main_path"])
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = False
    try:
        module.get_settings.cache_clear()
    except AttributeError:
        pass
    return module


@pytest.mark.asyncio
async def test_terminal_cancelled_parent_status_blocks_old_worker_completion_persist(
    recovery_db: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    job_id = recovery_db["job_prefix"] + "-terminal-cancel-fence"
    owner = "dashboard-recovery-terminal-cancel-owner"
    file_name, result = _recoverable_upload(recovery_db, job_id)
    await _insert_job(
        recovery_db["runtime_dsn"],
        tenant_id=recovery_db["tenant"],
        job_id=job_id,
        file_name=file_name,
        status="cancelled",
        result={"cancelled_by": "api", **result},
        lease_owner=owner,
        lease_expires_sql="TIMEZONE('utc', NOW()) + INTERVAL '30 seconds'",
    )

    module = _load_main_for_direct_use(recovery_db, monkeypatch)
    pool = await asyncpg.create_pool(recovery_db["runtime_dsn"], min_size=1, max_size=2, timeout=5)
    try:
        module._db_pool = pool
        job = module.IngestionJob(
            job_id=job_id,
            tenant_id=recovery_db["tenant"],
            status="completed",
            file_name=file_name,
            file_type="text",
            progress=1.0,
            stages=[],
            result={"completed_by": owner, **result},
            created_at=module.datetime.utcnow().isoformat(),
            updated_at=module.datetime.utcnow().isoformat(),
        )
        module.ingestion_jobs[job_id] = job
        with pytest.raises(module.DashboardIngestionLeaseLostError):
            await module._persist_dashboard_ingestion_job_update(
                recovery_db["tenant"], job, expected_lease_owner=owner
            )
    finally:
        await pool.close()
        module._db_pool = None

    row = await _job_row(recovery_db["runtime_dsn"], tenant_id=recovery_db["tenant"], job_id=job_id)
    assert row is not None
    assert row["status"] == "cancelled"
    assert row["lease_owner"] == owner
    result_metadata = (row["metadata"] or {}).get("result") or {}
    assert result_metadata.get("cancelled_by") == "api"
    assert result_metadata.get("completed_by") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("job_prefix", "tenants"),
    [
        ("production", ["production-tenant"]),
        ("dash-recovery-not-generated", ["dash-recovery-not-generated-tenant"]),
        ("dash-recovery-012345abcdef", ["tenant-a"]),
        ("dash-recovery-012345abcdef", ["dash-recovery-012345abcdef-tenant", "tenant-b"]),
        ("dash-recovery-012345abcdef", []),
    ],
)
async def test_recovery_cleanup_rejects_invalid_scope_before_connecting(
    job_prefix: str, tenants: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unexpected_connection(_dsn: str) -> None:
        pytest.fail("invalid cleanup scope must be rejected before connecting")

    monkeypatch.setattr(sys.modules[__name__], "_connect", unexpected_connection)
    with pytest.raises(ValueError, match="Cleanup requires"):
        await _cleanup("unused-runtime", "unused-identity", tenants=tenants, job_prefix=job_prefix)
