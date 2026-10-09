# Replay consistency closure — 2026-09-07

## Outcome and scope

R06 from the [repository closeout review](repository-closeout-review-2026-09-07.md)
is repaired locally. The aggregate **finish the project** goal and full C01–C15
ledger remain active. This does not repair producer handoff publication, certify
live systems, establish multi-worker admission or make the full tree merge-ready.

The previous review turn was evidence-producing progress. This continuation
reproduced the replay defect against real PostgreSQL, changed the replay read/lock
order, added regressions and refreshed stale user-facing setup documentation.

## Reproduction and repair

Before the fix, a committed call at sequence 1 was loaded by the replay session.
A separate PostgreSQL transaction then projected a transcript, recording and
terminal event through sequence 4 but held the call row lock without committing.
The replay task was started and `pg_stat_activity` confirmed it was actually
waiting on the database lock. After the writer committed, old replay returned:

```text
AssertionError: assert ('queued', 1, 1) == ('completed', 4, 4)
1 failed in 2.90s
```

The tuple is `(call.status, call.projected_sequence, replayed_count)`. This
converted the review's source-inferred interleaving into a dynamic reproduction.

The [service repair](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:563)
reuses the existing locking design:

1. Read one immutable raw event only to locate the call identity.
2. Acquire the existing call row lock and refresh its ORM state, preserving the
   helper's flush-before-refresh behavior.
3. Read the authoritative full inbox after lock acquisition.
4. Validate contiguous history, reset only engine-derived projection artifacts
   and replay inside the caller-owned transaction.

No gap skipping, new lock service, new dependency, schema migration or change to
the ordinary-ingest batching algorithm was introduced. Explicit full replay now
reads one anchor plus the full history; the existing SQL-result regression
asserts `[1, 303]` instead of `[303]`. This is an intentional extra identity read,
not a weakening of ordinary-ingest row-count bounds.

## Regression coverage

- Real PostgreSQL lock wait with new transcript/recording/terminal events.
- Real PostgreSQL lock wait where committed history initially has a gap that
  the competing writer fills before releasing the call lock.
- Completed status/watermark, all projected inbox rows bound to the same call,
  exactly one transcript/recording and exactly four engine-derived call events.
- Repeated replay remains stable and persisted raw envelopes remain unchanged.
- Recovery creates a previously missing call projection from raw inbox history.
- Empty history remains a 409 replay conflict.
- Product-call, provider-call and tenant identity conflicts roll back with and
  without a previously existing projection: no partial artifacts or watermark
  advancement survive.
- Existing tests still cover permanent sequence gaps, post-commit broker outage,
  failed-commit/no-publish behavior and duplicate-free corrupted-projection repair.

The local conflict tests run through the authenticated replay API. The
concurrency tests use independent real PostgreSQL connections, not mocked locks
or sleeps as proof that a lock was reached.

## Changed files and simplifications

Implementation/test changes:

- [call_service.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:563):
  move authoritative replay history behind the existing identity lock.
- [test_session_transactions_postgres.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_session_transactions_postgres.py):
  two lock-wait interleavings, artifact/history checks and owned fixture cleanup.
- [test_call_engine_replay.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_call_engine_replay.py):
  eight new deterministic cases and precise helper dictionary annotations.
- [test_call_engine_ingest.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_call_engine_ingest.py):
  explicit anchor-plus-full-history result accounting; normal-ingest bounds unchanged.

Documentation now distinguishes local source from a tracked release, canonical
OpenCall ownership from the root compatibility runtime, executable frontend
scripts from nonexistent npm commands, and implemented flows from unavailable
onboarding/recovery and uncertified media:

- [Root README](/mnt/nvme1tb/repos/voice-agent-v5/README.md).
- [Project master guide](/mnt/nvme1tb/repos/voice-agent-v5/docs/project_master_guide.md).
- [Active frontend README](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/README.md).
- [Verification guide](/mnt/nvme1tb/repos/voice-agent-v5/docs/development/PROJECT_VERIFICATION.md).
- [Frontend guidance](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/AGENTS.md):
  correct local tooling/data, lazy routes, access-token and SSE-ticket facts
  identified during the independent documentation pass; preserve the backup,
  no-direct-runtime and production mock-gating safeguards.

The original review gained a follow-up link rather than silently rewriting its
historical results. The bounded plan and aggregate ledger record the repair
without changing the goal's definition. No backup frontend or root/backend
AGENTS instructions were edited.

## Verification

| Check | Result |
| --- | --- |
| Pre-fix real PostgreSQL race | Failed as expected: queued/1/1 versus completed/4/4 |
| Replay + ingest + PostgreSQL session tests | Final source: 38 passed, including 8 actual PostgreSQL cases; 27.85 seconds; owned-volume teardown assertions passed |
| Full backend | 645 passed, 49 opt-in skips, 2 warnings; 61.58 seconds |
| Root runtime | 348 passed, 8 opt-in skips, 15 warnings; 4.03 seconds |
| Actual local product–engine integration | 9 passed; 21.77 seconds |
| Root/backend static | Ruff passed; mypy passed for 52/101 source files |
| Changed-file strict static | Ruff and strict mypy passed for all 4 source/test files |
| Contracts/release inputs | v1/v2 manifests, tool schemas and lock consistency passed |

Final implementation/test SHA256 fingerprints (paths relative to `backend/`):

```text
91ef78c947673bdc16f06f918958ec817e5a0d981fe81994445fd9a6713da9a1  src/control_plane/services/call_service.py
bf46cd826b35e7d7b399f531ecb853a824c31738c73870a3cc832d7b0c699bbc  tests/test_session_transactions_postgres.py
0c9e871d9c72e93c8cfa5bf7bc7493d231cb4a5c21b64cdb6e5eb570c07289bb  tests/test_call_engine_ingest.py
2e3b13ba617050187606da72228715f082fe5929533d73fb28fee2b33be3c4b0  tests/test_call_engine_replay.py
```

Focused command, from `backend/`, using its own interpreter:

```bash
TMPDIR=/mnt/nvme1tb/voice-agent-review-UmGcpk \
RUN_POSTGRES_MIGRATION_INTEGRATION=1 \
SUPABASE_URL= SUPABASE_KEY= SUPABASE_SERVICE_ROLE_KEY= SERVICE_ROLE_KEY= \
PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_session_transactions_postgres.py \
  tests/test_call_engine_replay.py tests/test_call_engine_ingest.py \
  -q --tb=short --show-capture=no
```

The full runs used `scripts/verify_p0_p1.sh` targets `backend`, `root`, `static`
and `release-inputs`. The local integration explicitly enabled
`RUN_PRODUCT_ENGINE_INTEGRATION=1` with the existing sibling engine and separate
backend/root interpreters. External CRM credential variables were cleared.

The root filesystem remained capacity-constrained. Python temporary files were
placed on NVMe. The session-transaction PostgreSQL fixture now removes only its
newly created unique container and associated anonymous data volumes, and
asserts those exact volumes no longer exist. Docker's installed CLI documents
that `rm --volumes` removes anonymous volumes. No historical/dangling volume
pruning or cleanup of unrelated services/data was performed. Other fixtures'
cleanup paths still need a separate bounded pass before another large Docker run.

Not freshly run in this batch: frontend browser/type/build (previous 61-pass
checkpoint retained), full PostgreSQL/Redis/proxy aggregate, release images,
sibling engine full suite, live providers/CRM, load/soak or restore/rollback.
The nine actual local product–engine tests are not provider/media certification.

## Independent review and limits

- Code/spec/security reviewer: **APPROVE** for R06, six files inspected; direct
  changed-file Ruff and strict mypy passed independently. LSP transport was
  unavailable and is not counted as clean LSP evidence.
- Architecture reviewer: **CLEAR** for R06, four files inspected. The pre-lock
  anchor does not reconstruct state; the post-lock full history does. The
  immutable-history contract remains essential.
- Final fixture cleanup: independent code **APPROVE** (three files inspected)
  and architecture **CLEAR** retained; final-source 38-test rerun and strict
  static checks passed. The service implementation did not change after its
  original approval.
- Documentation final readback: **APPROVE**, four documentation files reviewed
  with package/config/client/SSE/route/verifier source spot checks and no
  remaining in-scope factual errors. The initial **COMMENT** about adjacent
  stale frontend AGENTS facts was resolved before this final verdict. No
  frontend application code changed.

Remaining adjacent risk: simultaneous first projection when no call row exists
is not a new concurrency guarantee of this patch. The deterministic missing-call
recovery test passes; concurrent creation still depends on existing uniqueness
and transaction behavior and needs its own PostgreSQL regression.

Producer handoff consensus remains paused. Current PRD/test-spec hashes were
rechecked without editing or implementing their unresolved storage, history,
negotiation, recovery and rollback decisions. Canonical CRM write uncertainty,
legacy CRM/TwiML, process-local tickets, onboarding/recovery, immutable release/CI
and live/operational qualification remain open. No goal completion, commit,
push, remote change, dependency addition, migration or deployment is claimed.
