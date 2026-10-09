# CRM writes with unconfirmed completion

Applies to the canonical control-plane gateway and Supabase CRM adapter, not the
root compatibility runtime's synchronous tools. This is an operational procedure;
the local tests do not certify a live CRM deployment.

## What the caller can conclude

- `tool_timeout` before mutation entry: preflight did not reach the CRM mutation.
- `crm_request_failed` for a connect/pool failure or explicit ordinary 4xx rejection:
  this request did not establish a successful write.
- `tool_execution_uncertain` with `result.uncertain: true`: a write may have
  completed. Do not tell the customer that it definitely failed or definitely
  succeeded. The outer response retains `outcome: failure` for compatibility;
  the uncertainty flag/error is the authoritative distinction.
- A cancelled request may leave a `reserved` audit. Its replay is also uncertain,
  because cancellation cannot undo a remote commit.

The gateway tracks mutation entry per execution task. A timeout during connection
setup after entering a mutation is conservatively uncertain unless the adapter
can report a specific pre-dispatch connection/pool error. HTTPX network timeouts
are inactivity limits; the gateway separately bounds the entire handler, including
preflight and readback, with its read/write deadline.

## Safe replay and readback

1. Retain the original call, tool, invocation and audit IDs. The persisted call
   determines the establishment; its active CRM binding determines the organization.
   Never accept organization selection from model arguments.
2. Repeating the **same invocation** reads the durable audit without redispatching
   the CRM mutation. It is not a command to retry or reconcile the write. A new
   invocation is a new operation and bypasses that deduplication boundary.
3. Idempotent customer/fact/task POSTs may make one read-only lookup after a lost,
   malformed or ambiguous response. Lookup uses the same organization plus phone
   (customer) or idempotency key (fact/task). An existing valid row can confirm the
   desired record exists. Missing/failed readback does not prove non-commit.
4. An operator can inspect the destination and correlate its row with the recorded
   operation identity. Keep CRM keys and sensitive row contents out of public
   logs, screenshots and model-facing responses.
5. PATCH has no destination operation ID that proves causality. Merely observing
   matching fields later cannot prove which concurrent request wrote them. Review
   destination audit/history and current state before any compensating or new write.

Never delete/reset the original gateway audit, change its invocation ID to force
a retry, or repeatedly POST while readback is unavailable. No automatic uncertain-
audit reconciliation endpoint is currently provided. Recovery requires an explicit
operator decision backed by destination evidence.

## Handoff callback tasks

Callback customer lookup/creation derives the customer endpoint from the persisted
call: `from_e164` for inbound, `to_e164` for outbound. Unknown direction is rejected
before CRM I/O. Missing customers use the shipped `lead_source` column. The active
establishment binding supplies the CRM organization; no model argument selects it.

Older fallback attempts may have used the unsupported `source` field or, for
outbound calls, the business endpoint. This correction does not rename customers,
move tasks, delete rows or replay historical attempts. Inspect the original call,
organization and destination evidence before any explicit reconciliation.

Explicit uncertain CRM completion stops automatic fallback retries and records
`uncertain: true`, `retry: false` in the fallback result. The existing coarse
`failed`/`fallback_failed` statuses do not mean the remote task was not created.
Preserve historical `handoff-fallback:<handoff-id>:attempt:<n>` keys when inspecting
older attempts. Do not relabel them with a new stable key and send another task.

The fallback worker now commits its reservation and a
`call.handoff.fallback.started` audit before external dispatch, with no open
product database transaction during that I/O. The audit retains the attempt,
original destination organization, customer phone, command key and call/trace
identities. Use that original organization for readback even if the active CRM
binding has since changed; do not infer the historical destination from today's
binding.

A `running` attempt whose lease expires or is missing is recovered as uncertain
without dispatching again, including at the attempt limit. Late results cannot
overwrite a changed attempt/status/owner/lease or a terminal call. A failed result
commit therefore does not authorize a second task creation. Keep the original
started audit and per-attempt key; inspecting the destination is read-only until
an explicit reconciliation decision is made.

This closes the tested local crash/replay boundary, not historical destination
reconciliation, exactly-once execution or a live recovery workflow. There is no
automatic uncertain-attempt reconciliation endpoint. Warm browser bridges have
a separate [recovery boundary](warm-handoff-reconciliation.md).

## Destination schema prerequisite

Existing CRM databases with the historical
[`20260824_add_crm_tool_idempotency.sql`](../../database/migrations/20260824_add_crm_tool_idempotency.sql)
need the forward-only
[`20260907_fix_crm_tool_idempotency_conflict_targets.sql`](../../database/migrations/20260907_fix_crm_tool_idempotency_conflict_targets.sql)
before relying on fact/task `on_conflict=org_id,idempotency_key`. The old partial
unique indexes alone do not satisfy that predicate-free conflict target. The
correction adds full nullable unique indexes; the fresh baseline includes them.
Multiple manual rows with NULL keys remain allowed, and existing data and partial
indexes are preserved. Do not rewrite the historical migration or delete records
to apply this correction.

The correction has only been applied to disposable test databases. Before a
deployed rollout, inspect the actual schema/index definitions, available space,
backup/restore procedure and maintenance window. Ordinary index creation can
block writes, and keeping both index sets adds storage and write-maintenance
cost. A successful `IF NOT EXISTS` run alone does not verify the definition of an
already-present same-named index. These caveats follow PostgreSQL's
[`CREATE INDEX` contract](https://www.postgresql.org/docs/16/sql-createindex.html).
Apply only under the deployment's approved change procedure, then qualify the
real PostgREST read/write path and its schema cache. This runbook is not
authorization to change a live CRM.

## Qualification

Run the isolated tests before promotion:

```bash
cd backend
RUN_POSTGRES_MIGRATION_INTEGRATION=1 PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_crm_write_uncertainty.py tests/test_tool_gateway_postgres.py \
  tests/test_crm_destination_idempotency.py tests/test_crm_postgrest_integration.py \
  tests/test_handoff_fallback.py tests/test_handoff_fallback_durability.py -q
```

Use cleared external CRM credentials and a temporary directory with enough space.
These tests create only disposable local fixtures. The shipped integration fence
includes the PostgreSQL CRM tests; default backend runs skip their opt-in cases.
The PostgREST tests use real local HTTP and the shipped CRM schema with synthetic
JWT/service-role credentials. A test transport strips `/rest/v1` for direct
PostgREST; it is not a test of deployed Supabase ingress or tenant RLS policies.
Live qualification still requires the deployed CRM schema, PostgREST behavior,
tenant binding, credentials, read/write evidence and operator rollback procedure.

HTTP behavior references: [HTTPX timeouts](https://www.python-httpx.org/advanced/timeouts/)
and [HTTPX exceptions](https://www.python-httpx.org/exceptions/). Classification was
checked against installed HTTPX 0.28.1 and httpcore 1.0.9; HTTP/network failure alone
does not prove application-level rollback.
