# DATABASE MIGRATIONS

## OVERVIEW
Supabase/Postgres SQL migrations support the CRM, calendar, and simple textual knowledge baseline. The removed in-repo RAG/vector schema is out of scope.

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| Fresh CRM schema and RLS | `database/schema.sql` | Includes customer facts/action items and both idempotency index forms |
| Calendar support | `20260107_add_calendar_connections.sql`, `apply_calendar_migration.py` | Existing calendar migration utility |
| CRM idempotency upgrade | `20260824_add_crm_tool_idempotency.sql`, then `20260907_fix_crm_tool_idempotency_conflict_targets.sql` | Ordered additive changes for existing CRM databases |
| CRM index behavior test | `backend/tests/test_crm_destination_idempotency.py` | Fresh schema, legacy upgrade, and PostgREST conflict-target coverage |

## CONVENTIONS
- For existing CRM databases, apply the August 24 migration first. It adds nullable `idempotency_key` columns to `customer_facts` and `action_items`, then unique partial indexes on `(org_id, idempotency_key)` where the key is not null.
- Apply the September 7 forward correction second. It adds full unique indexes on the same column pairs. PostgREST `ON CONFLICT (org_id,idempotency_key)` cannot infer the earlier partial indexes without a predicate; the full indexes support that target. PostgreSQL permits multiple null keys, so manual rows remain allowed.
- Fresh `database/schema.sql` already defines both partial and full unique indexes. Existing-database migrations are additive and preserve the earlier indexes and stored rows; do not rewrite the historical migration or remove data to apply the correction.
- `CREATE INDEX IF NOT EXISTS` does not validate a same-named existing index's definition. Follow the approved change process and inspect actual indexes, backup/restore, space, and locking impact before a deployed rollout. These files are not evidence of a migration having been applied anywhere.
- Tenant identity and RLS helpers come from `database/schema.sql`: `organizations(id)`, `get_my_org_id()`, and `is_super_admin()`. Preserve RLS and organization scoping when changing CRM tables or policies.
- SQL functions are an API used by Python code. Match signature changes with code and test updates.

## ANTI-PATTERNS
- Do not reintroduce removed RAG/vector migrations or mix a future external RAG tenant schema into this `org_id` database without an integration plan.
- Do not drop RLS/helper dependencies or weaken tenant scoping when editing CRM or knowledge tables.
- Do not assume the CRM SQL migrations have an automatic runner. No automatic CRM migration runner was found; the calendar helper is not a CRM migration runner.
- Do not use `docker compose up` as a migration verification gate, and never point migration tests at an existing application database.

## VERIFY
Use the opt-in, disposable PostgreSQL integration case from `backend/`, as documented in `docs/development/PROJECT_VERIFICATION.md` and `docs/runbooks/crm-write-reconciliation.md`:

```bash
cd backend
RUN_POSTGRES_MIGRATION_INTEGRATION=1 PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_crm_destination_idempotency.py -q
```

This test checks the legacy partial-index failure, repeatable forward correction, row/index preservation, PostgREST-style conflict targets, and fresh-schema behavior. It creates and cleans up disposable local PostgreSQL fixtures. The opt-in test is local evidence only, not authorization to migrate a deployed database or proof of deployed PostgREST/RLS behavior.
