# Database Migrations

Triple-Hybrid RAG treats schema migration work as contract-first and read-only by default.

## Naming

- Migration files live under `database/migrations/`.
- Use sequential, deterministic filenames in the form `V{NNN}__{description}.sql`.
- The numeric prefix must advance monotonically so migration ordering is stable.
- If a change needs rollback documentation, pair the `UP` file with a matching `DOWN` migration entry or companion file.

## Baseline

- `database/schema.sql` is the source-controlled baseline for a clean repository schema state.
- New migrations should preserve the current baseline shape unless a reviewed change intentionally expands it.
- `thr db-migrate --check` validates the checked-in baseline and reports drift without applying SQL.

## Idempotency

- Prefer additive SQL.
- Use `CREATE TABLE IF NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`, `CREATE OR REPLACE FUNCTION`, and `ADD COLUMN IF NOT EXISTS` where appropriate.
- Re-running a migration file should not duplicate objects or require manual cleanup.

## Rollback Policy

- Every `UP` migration must have a matching `DOWN` migration section or file.
- `DOWN` must restore the previous contract or clearly document any irreversible limit.
- If rollback cannot be made safe, stop and request a maintainer decision before shipping.

## Destructive Change Approval

- Destructive changes include dropping tables, dropping columns, rewriting keys, or irreversibly transforming stored data.
- These changes require explicit approval under `docs/ARCHITECTURE_DECISION_LEDGER.md` before merge.
- Do not hide destructive work inside a baseline refresh or an idempotent guard.

## Verification

Run these checks for migration work:

```bash
uv run pytest tests/test_database_migrations.py -v
uv run ruff check src/triple_hybrid_rag/cli.py tests/test_database_migrations.py
```

The governance check is read-only:

```bash
uv run thr db-migrate --check
```

It exits `0` for a clean baseline and non-zero when drift is detectable.
