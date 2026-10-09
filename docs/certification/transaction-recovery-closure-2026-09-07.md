# Current source: transaction and recovery follow-through — 2026-09-07

Status: bounded transaction, consumer-contract and frontend recovery batch
verified locally and independently reviewed. **Project/production recommendation:
REQUEST CHANGES; architecture BLOCK.** This is a
continuation of the full C01–C15 completion objective, not a declaration that the
project is finished. The earlier [source-state review](source-state-review-2026-09-07.md)
is a dated pre-repair baseline; its six backend failures are no longer current.

## Verified improvements

### Transaction correctness

[SQLite session setup](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/db/session.py:93)
now owns `BEGIN`, so a released first savepoint cannot escape outer rollback.
Three rollback variants failed before the fix; all five commit/rollback cases
now pass, with independent observer sessions and post-commit callback checks.
The hooks preserve Python 3.11 support and do not change PostgreSQL engine
configuration. This follows the documented
[SQLAlchemy SQLite transaction recipe](https://docs.sqlalchemy.org/en/20/dialects/sqlite.html#enabling-non-legacy-sqlite-transactional-modes-with-the-sqlite3-or-aiosqlite-driver).

The full suite exposed two related assumptions and both were addressed:

- The demo FK test now sets and restores the driver PRAGMA before the transaction,
  preserving FK enforcement assertions; it does not change production FK policy.
  SQLite documents that [foreign-key enforcement cannot be changed inside a transaction](https://www.sqlite.org/pragma.html#pragma_foreign_keys).
- [Outbound validation closes its read transaction before waiting on the dispatch lock](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/calls.py:1672).
  The duplicate request previously retained a reader lock and blocked reservation
  commit. The existing concurrency test was reproduced failing, then passed.
  A new real-ASGI/authentication test uses canonical independent sessions and
  proves two requests produce one reservation and one fake-engine dispatch.
  Reservation commits still precede engine I/O. This is not a general SQLite
  multi-writer/load certification.

Three new Docker PostgreSQL tests use migrations plus the canonical session
factory: nested commit/rollback and callbacks, and actual HTTP rejection of a
transport-changing v2 handoff with no rejected inbox row left behind. All pass.

### Consumer contract verification

The strict v2 consumer already had typed audit-only handoff payloads. This batch
finishes its verification: the installed `referencing` API is called correctly,
the actual HTTP client paths/headers/bodies are checked, all 33 v2 artifacts are
hashed, and the canonical root gate checks both manifests. The focused v2/P0
contract suite passes 52 tests.

This does **not** fix the sibling producer's skipped handoff markers or prove
publish/fetch/retry/replay identity across that boundary. No v1 artifact or sibling
source was changed in this batch.

The architecture re-review confirmed the gap in actual producer source:
[handoff markers](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:1465)
consume event sequence positions but are absent from the
[publishable set](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/call_engine_v1.py:576).
The [publisher](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/publisher.py:38)
marks them `unmappable`; the
[retry selector](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/dispatcher.py:17)
does not select that state. Product projection
[stops at the gap](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:527).
These source facts establish a continuity defect; a stuck terminal event in a
live provider call was not reproduced. Historical fetch envelopes and same-ID raw
event conflict checks mean recovery must preserve identity, not rewrite old
`runtime.error` envelopes into typed handoff events in place.

### Frontend recovery

The first SSE repair passed an invalidation-log test but missed detail/artifact
queries and used broad cache prefixes. Integration review rejected that as
insufficient. The completed replacement uses selected-tenant query predicates.
The author, leader and independent reviewer ran the rendered recovery test: real React Query
observers refresh call status, transcript, recording, handoff queue, KPIs, call
volume and agents after reconnect with no subsequent event; observed foreign
tenant queries remain untouched and stale opens are inert. The combined SSE
browser/static suites pass 17 tests (7 browser, 10 static).

Handoff cleanup now clears matching claim/media state on local cancel/decline
and authoritative remote terminal state. Separate claim and media generations
guard delayed operator, claim and renewal responses. An explicit post-claim
refresh distinguishes successful absence from stale cached absence or failed
refresh; starting media does not invalidate that queue reconciliation.

Review exposed three gaps during implementation: delayed claim ownership,
first-fresh-queue terminal absence, and unmount cleanup invalidating only media
after the generation split. All have been corrected. The last regression now
captures the pending mutation, waits for it to settle, drains its continuation
and checks outgoing requests. Restoring old cleanup reproduced a claim POST after
unmount (`1 !== 0`); final cleanup passes and prevents post-unmount queue refetch.
The source fix was independently re-reviewed. Logout exercises the auth boundary;
normal tenant switching is intentionally blocked while writes are pending.

The first combined frontend run passed 60/61 tests, exposing an older operator
fixture that returned an empty queue immediately after claim success while
expecting the panel to remain. Its mock now models a claimed row first and a
separate explicit remote removal. Both focused browser suites pass; these use
media/provider doubles, not real WebRTC/TURN certification.

## Fresh verification

| Check | Result |
| --- | --- |
| Root canonical gate | 348 passed, 8 opt-in skips; schema validator clean; v1/v2 manifests and whitespace pass |
| Backend final frozen source | 634 passed, 44 opt-in skips, 2 deprecation warnings, 48.58 seconds |
| PostgreSQL integration gate | 37 passed, including the 3 new canonical transaction tests |
| Redis/events/auth integration gate | 45 passed |
| Product/engine local integration | 9 passed; repeated after the final outbound transaction change |
| Shipped nginx proxy integration | 3 passed |
| Python static checks | Root/backend Ruff pass; mypy 52/101 source files pass |
| Release inputs | Python locks current; npm direct manifest/lock specifications agree |
| Frontend final frozen source | 61 passed, 0 skipped; TypeScript and production build pass; test phase 66.48 seconds |

Real PostgreSQL/Redis/nginx and two-app local integration use isolated owned test
resources; provider/media/CRM effects are doubles, not live certification.
Supabase credentials were cleared for test execution. Owned test containers were
removed by their fixtures; unrelated running services were not changed.

No new image build, sibling full-suite run, live Twilio/Meta/Coturn/CRM action,
dependency vulnerability audit, load/soak, deployed alert or restore/rollback drill
is claimed. No commit, push, remote change or deployment was performed.

## Current overall assessment

The product has meaningful working foundations: tenant-aware control-plane
authorization, governed runtime provisioning, strict event validation and replay,
durable campaign reservations, bounded authentication work, audited CRM gateway
boundaries and an operational frontend. Preserve these and the intentional
removal of embedded RAG. It is no longer accurately described as only a skeleton
or a frontend without tooling.

The highest-value next work is closure of contracts and user journeys, not a
rewrite or more UI polish:

| Priority | Still open | Concrete exit condition |
| --- | --- | --- |
| HIGH | Producer handoff continuity | Real producer → publisher → consumer → terminal/replay tests, including already-unmappable markers and historical raw identity |
| HIGH, topology-dependent | Process-local SSE/media/simulation tickets | Shared atomic one-time consume/TTL, or an explicitly enforced single-process pilot; cross-worker/restart tests |
| HIGH, legacy shared-data exposure | Unscoped root CRM tools | Disable that exposure or use trusted tenant context/governed gateway; two-tenant read/write proof |
| HIGH, release | Untracked release inputs and missing CI | Intentional tracked locks/manifests/contracts/migrations, pinned release identities, mandatory gates and correct publishing destination |
| MEDIUM | First-user onboarding/recovery | Invitation delivery/acceptance/expiry/replay/revocation and password reset; current pending records and unavailable routes are not complete journeys |
| MEDIUM | Ingest cost grows with full history | Fetch the pending suffix under the projection watermark; preserve explicit full replay and measure row/query growth |
| MEDIUM, legacy-only | Malformed TwiML/path/topology and uncertain sync-tool effects | Keep unsupported modes disabled, or qualify XML/public endpoint and idempotent/reconcilable side-effect semantics |
| Required certification | Voice, handoff, CRM, campaigns, operations | Real media/provider/tenant evidence, failure/retry, observability, representative load and recovery/rollback |

Evidence: [ticket stores](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:94),
[legacy CRM lookup](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_customer.py:38),
[full-history ingest](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:512),
[pending invitation](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/users.py:195),
[unavailable reset](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/auth.py:157).
The independent reviews below provide scope and limitations; the earlier report
retains detailed legacy/protocol evidence.

Git readback confirms only `.gitkeep` is tracked in the Alembic revision directory;
both Python locks, frontend package files and contracts remain untracked. `origin`
still points to `matheusfalcaopinto/triple-hybrid-rag`, which requires an explicit
destination decision before publication. Do not blindly stage the dirty tree.

Optimization order: fix incremental ingest before micro-optimizing React; retain
batched enrollment, SQL aggregates, bounded exports and route splitting. Measure
voice end-of-turn/first-audio, interruption/clear, tool latency, projection lag and
dispatch lag under representative concurrency before adding caches or services.
Large router/service files are maintenance pressure, not proof of a defect by size.

Fresh production browser-smoke measurement: 249,470 initial JavaScript bytes,
804,827 total JavaScript bytes, 53 chunks, no eagerly loaded operational page
modules. These are build bytes, not transferred bytes or measured user latency.

## Independent review and changed-file ownership

The code-review skill required separate clean-context code and architecture lanes.
The code lane reviewed 31 focused files and ran 75 passing backend tests plus
manifest, release-input and focused static checks. It recognizes the transaction
and consumer fixes and retains REQUEST CHANGES for project/production closure.
The frontend lane initially reviewed 12 files plus backend contract context,
then re-reviewed 9 recovery/test files. It withdrew the SSE finding after the
stronger rendered recovery proof. The handoff review caught delayed-claim and
queue-absence gaps; final integration inspection reopened the unmount issue,
which the independent reviewer reproduced and then amended as source-fixed.
Its final bounded verdict is **APPROVE**, with the final combined frontend gate
condition now satisfied. This approval covers S05/S10 recovery, not production
media, the entire dirty tree, or the aggregate project.
The architecture lane rechecked 14 files, including the sibling producer's
serializer, publisher and retry selector. Its amended verdict is **CLEAR for the
bounded transaction/consumer patch, BLOCK for production**, with S02 still open.
Consumer fixtures do not establish producer continuity. Review file counts
overlap and are not an every-line audit; unavailable Python-LSP coverage is not
claimed.

Application changes in this batch:
[session.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/db/session.py:93),
[calls.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/calls.py:1672),
[useSSE.ts](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useSSE.ts:177),
and [HandoffsQueue.tsx](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/handoffs/HandoffsQueue.tsx:101).
Regression/contract changes: SQLite and PostgreSQL transaction tests, demo seed
and outbound concurrency tests, v2/P0 contract tests, v2 manifest, canonical gate
and fence, SSE, WebRTC and operator-state browser/static fixtures. Documentation: this checkpoint,
the C01–C15 ledger and the P0/P1/P2 plan's stale completion claims. These are batch
ownership boundaries; the whole dirty Git diff includes substantial prior user work.
No new dependency or broad cleanup abstraction was introduced.

## Closure summary

The earlier review's S01 (SQLite atomicity), S05 (missed-state reconnect), S06
(consumer contract verification) and S10 (claimed-handoff cleanup) are closed at
the local regression-tested scope. S02 producer continuity, S03 shared admission,
S04 legacy tenant isolation, S07 ingestion cost, S08 legacy routing and S09
uncertain tool completion remain open, along with onboarding, release and live
qualification. No known failing check remains in this bounded batch; that does
not mean the project has no known defects or is complete.
