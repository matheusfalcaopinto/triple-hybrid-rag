# CONTROL-PLANE SOURCE GUIDE

## OVERVIEW
The control plane is the product/API authority for tenant-scoped records and call projections. OpenCall is the separate provider and media engine, reached through the versioned call-engine contract. Keep API, service, worker, and migration behavior aligned at their durable boundaries.

## WHERE TO LOOK
| Concern | Source | Validation |
|---------|--------|------------|
| Application lifecycle, readiness, and router registration | `app.py` | `../../tests/test_api.py`, `../../tests/test_readiness_signaling_boundaries.py` |
| Call endpoints, outbound reservation, and handoff ownership | `api/routers/calls.py` | `../../tests/test_outbound_reconciliation.py`, `../../tests/test_handoff_claim_durability.py` |
| Engine event ingress and replay endpoints | `api/routers/ingest.py` | `../../tests/test_call_engine_ingest.py`, `../../tests/test_call_engine_replay.py` |
| Engine command and response adapter | `services/call_engine.py` | `../../tests/test_call_engine_client.py`, `../../tests/test_simulation_round_recovery.py` |
| Inbox, event reduction, call projection, artifact jobs | `services/call_service.py` | `../../tests/test_call_engine_ingest.py`, `../../tests/test_call_engine_replay.py` |
| Runtime tool authorization, audit, CRM effects | `services/tool_gateway.py` | `../../tests/test_internal_tools.py`, `../../tests/test_crm_write_uncertainty.py` |
| Durable simulation operations and recovery | `services/simulation_service.py` | `../../tests/test_agent_simulation_durability.py`, `../../tests/test_simulation_readback_contract.py`, `../../tests/test_simulation_effect_fences.py` |
| Periodic runtime, post-call, campaign, and fallback work | `workers/worker.py` | `../../tests/test_post_call_jobs.py`, `../../tests/test_handoff_fallback_durability.py`, `../../tests/test_campaign_dialer.py` |
| Async session lifecycle and commit callbacks | `db/session.py` | `../../tests/test_sqlite_transaction_atomicity.py`, `../../tests/test_session_transactions_postgres.py` |
| ORM schema and revision history | `db/models/`, `migrations/versions/` | `../../tests/test_migrations.py`, `../../tests/test_simulation_migration_safety.py` |
| Engine request/event schemas | `schemas/ingest.py`, `../../../contracts/call-engine/` | `../../tests/test_call_engine_v2_contract.py`, `../../tests/test_call_engine_ingest.py` |

## OWNERSHIP AND EFFECT BOUNDARIES
- `app.create_app()` composes routers. Check its prefixes before adding a route: calls are mounted under `/api/v1/calls`, v1 ingest under `/api/v1/ingest`, and the strict v2 ingest router under `/api/v2/ingest`.
- Routes enforce request identity and access, then use services for product transitions. The control plane persists tenant/product identities and projected state; it does not own provider placement, callbacks, media, or runtime artifacts.
- Call-engine events are recorded in the inbox and contiguous projection is advanced in the same database transaction. Event ID and per-engine sequence identify immutable deliveries; conflicting identity, tenant, payload, or sequence must not be treated as a duplicate.
- Ingest notifications are queued through `add_post_commit_callback()`. They are best-effort after commit, not part of projection durability; never publish a committed-state event before the database commit.
- Projection may pause behind a missing sequence. Replay rebuilds from the complete ordered inbox and requires a contiguous history beginning with `call.created`; replay is not engine conversation replay and must not mutate raw event history.
- Outbound dispatch and CRM/tool mutations can succeed remotely while their response or local finalization is lost. Keep the reservation/audit identity and fingerprint; classify the result uncertain and use scoped readback or reconciliation. Do not retry an uncertain external write with a new key.
- Tool tenant scope comes from the persisted call and active CRM binding, not model arguments. Preserve agent-version allowlists, write gates, invocation audit, and redaction in `ToolGateway`.
- Simulation operations reserve durable keys and ownership before engine/tool effects. Readback uses the same client key; expired or uncertain work does not transfer ownership or authorize redispatch. Engine round recovery reads the admitted round under its original identity and deadline.
- Workers run in a separate process with their own session lifecycle and settings. API-local locks and in-memory tickets are not cross-process coordination; verify deployment topology before relying on them.
- `db/session.py` owns the shared async engine, session factory, rollback behavior, and post-commit callbacks. Keep route and worker transactions on this session path rather than creating another engine.
- ORM metadata describes current models; Alembic revisions in `migrations/versions/` own persisted schema changes. Inspect the active revision chain and downgrade/data-loss effects before editing migrations. `app.py` readiness compares the database revision with configured Alembic head.

## VERIFICATION REFERENCES
- Focused behavior: run the relevant tests in the table from `backend/` using the backend test configuration.
- Transaction and locking assumptions that depend on PostgreSQL have dedicated integration tests, including `../../tests/test_session_transactions_postgres.py` and domain-specific `*_postgres.py` tests; SQLite passing does not prove PostgreSQL locking behavior.
- Migration correctness and destructive downgrade guards are covered by `../../tests/test_migrations.py` and `../../tests/test_simulation_migration_safety.py`.
- For overall verification scope and evidence limits, follow `../../../docs/development/PROJECT_VERIFICATION.md`. Local tests and readiness probes are not provider or deployment certification.
