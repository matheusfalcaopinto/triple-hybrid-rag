# Database Migrations

Triple-Hybrid RAG treats schema migration work as contract-first and read-only by default.

## Naming

- Migration files live under `database/migrations/`.
- Use sequential, deterministic filenames in the form `V{NNN}__{description}.sql`.
- The numeric prefix must advance monotonically so migration ordering is stable.
- Document an operational rollback for each incompatible write contract; do not generate destructive `DOWN` migrations for durable data.

## Baseline

- `database/schema.sql` is the source-controlled baseline for a clean repository schema state.
- New migrations should preserve the current baseline shape unless a reviewed change intentionally expands it.
- `thr db-migrate --check` validates the checked-in baseline and reports drift without applying SQL.
- Versioned migrations are applied only through explicit migration commands. Application startup must not create, mutate, or self-migrate database schema.

## Durable State Expansion

- `V001__baseline.sql` records the source-controlled baseline schema.
- `V002__provenance_and_durable_state.sql` is the approved additive migration for durable provenance and operational state.
- `V003__tenant_isolation.sql` makes tenant-scoped content and durable state fail closed without transaction-local tenant context.
- `V004__tenant_references_and_corpus_revisions.sql` adds tenant references and corpus revision contracts for new writes without rewriting legacy rows.
- `V005__occurrence_retrieval.sql` adds occurrence-aware retrieval readers while preserving existing public RPC compatibility.
- `V006__code_and_citation_contracts.sql` extends candidate fact, code, citation, and provenance contracts additively.
- `V007__authentication_session_lookup.sql` preserves authenticated session lookup outside content RLS boundaries.
- `V008__audit_and_workflow_idempotency.sql` is present and follows the same additive, explicit-apply policy for audit/workflow identity; coordinated validation has applied it in the local verification database.
- `V009__workflow_leases_and_analytics.sql` adds expiring workflow leases, checkpoint fencing, and durable analytics inputs/results with algorithm versions.
- `V010__langgraph_checkpoints.sql` provisions the optional LangGraph checkpoint schema explicitly. Its data tables enforce tenant RLS and retain the SDK checkpoint/blob/write contract. Runtime code must not call SDK `setup()`.
- `V011__identity_administration_role.sql` removes identity mutations from `thr_runtime` and grants them to a separate `thr_identity_admin` role.
- `V014__graph_write_queue.sql` adds the tenant-scoped `graph_write_queue` table with payload hashes, lease owner/expiry, fencing version, RLS/FORCE RLS, runtime grants, and compatibility read access to `rag_schema_migrations`.
- `V016__timestamp_defaults_use_timestamptz.sql` corrects 19 `TIMESTAMPTZ` defaults and the shared document/user/tenant update trigger to use `CURRENT_TIMESTAMP`. It preserves all stored values and V001-V015 checksums. Apply it explicitly with the migration operator connection; startup does not apply it.
- Together these migrations add tenant-scoped persistence for chunk occurrences, receipts, artifacts, jobs, readiness, eval runs, eval gates, feedback, graph events, graph write queues, sessions, audit/workflow state, and checkpoints.
- Eval evidence uses `rag_eval_runs` and `rag_eval_gates` keyed by `(tenant_id, run_id)` and `(tenant_id, gate_id)` so promotion evidence cannot cross tenants.
- Runtime code may write to these tables only after readers and compatibility paths can resolve legacy records. Backfill must use proved links only; no provenance should be reconstructed by assumption.

## Runtime credentials

The migration operator uses a separate schema-owning connection. `DATABASE_URL`
must use a login role that inherits `thr_runtime`, owns no content tables, has no
`BYPASSRLS`, and cannot mutate identity tables. Tenant context is set with
transaction-local `app.tenant_id`; connections without context cannot read content.
Current runtime validation also rejects credentials with identity mutation grants.
Apply all current migrations before using the current runtime.

Provision a different login inheriting only `thr_identity_admin` for dashboard
identity administration and set `AUTH_DATABASE_URL` to its connection string.
Do not grant that role to the content login. This role can manage users, tenants,
and memberships, and has no content-table privileges. Identity reads needed for
login/membership discovery remain available to the content connection for
compatibility. Authenticated session lookup uses its own transaction-local
`app.auth_session_id` policy and does not grant access to tenant content.

Neither connection string belongs in a committed TOML file, exported configuration,
or audit payload. The operator supplies credentials; migrations create only
non-login group roles. Application startup does not provision roles or tables.

The shared `rag_child_chunks` identifier remains a deduplicated content identity.
Its legacy document/parent columns are not the origin of every occurrence.
`rag_chunk_occurrences` binds the original document, parent, position, offsets and
page to that shared content. Requiring every occurrence to match the legacy child
document would incorrectly forbid cross-document content reuse.

## Idempotency

The fresh-install `database/schema.sql` records the exact migration checksums at
its end, using `baseline_history_sql(discover_migrations())`. Update that generated
footer when a migration is added, after the equivalent schema changes. This
history belongs only to the complete baseline; never stamp an existing database
to skip upgrades. The baseline parity test proves that the recorded versions
produce the same schema through the versioned migration runner. Historical views
must not be replayed over a newer baseline, because older definitions can remove
columns required by current readers.

V012 appends source identity, file/title and span fields to
`rag_retrieval_occurrences` while retaining its existing columns and the public
lexical/semantic RPC signatures. The view retains `security_invoker=true` and
tenant-qualified joins; it does not reconstruct missing legacy occurrences.

- Prefer additive SQL.
- Use `CREATE TABLE IF NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`, `CREATE OR REPLACE FUNCTION`, and `ADD COLUMN IF NOT EXISTS` where appropriate.
- Re-running a migration file should not duplicate objects or require manual cleanup.

## Rollback Policy

- Rollback is operational for durable-state migrations: ship a compatible release, disable incompatible writes through flags or policy, and keep the additive tables and data intact.
- Do not run destructive `DOWN` SQL after new tenant, provenance, evidence, or job data has been written.
- Keep the V016 defaults and trigger when rolling back application code. Previously shifted timestamps remain historical data; do not infer their original timezone or rewrite them automatically.
- If a schema change cannot be rolled back safely by compatibility and flags, stop and request a maintainer decision before shipping.

## Destructive Change Approval

- Destructive changes include dropping tables, dropping columns, rewriting keys, or irreversibly transforming stored data.
- These changes require explicit approval under `docs/ARCHITECTURE_DECISION_LEDGER.md` before merge.
- Do not hide destructive work inside a baseline refresh or an idempotent guard.

## Verification

Run these checks for migration work:

```bash
uv run pytest tests/test_database_migrations.py -v
uv run pytest tests/test_migration_runner_live.py -q
uv run pytest tests/test_evaluation_gate_repository_live.py -q
uv run ruff check src/triple_hybrid_rag/cli.py tests/test_database_migrations.py tests/test_evaluation_gate_repository_live.py
```

The governance check is read-only:

```bash
uv run thr db-migrate --check
```

Use `--status` to inspect migration history, `--apply` to execute pending migrations explicitly, and `--target` to stop at a specific version. `--check` exits `0` for a clean baseline and non-zero when drift is detectable. The live eval-gate repository test is skipped unless `THR_RUN_LIVE_EVAL_GATE_REPOSITORY=1` is set and `THR_EVAL_GATE_DATABASE_URL` points at an explicitly prepared PostgreSQL database.

The migration runner live suite requires `THR_MIGRATION_TEST_DSN` to select a
disposable PostgreSQL service. It creates isolated databases and login roles,
compares a legacy upgrade with the fresh baseline including `thr_langgraph`, and
tests failure/resume, checksums, concurrent migrators, RLS, identity grant denial,
connection reuse, and occurrence-aware MCP export. It never chooses a live
database implicitly.
