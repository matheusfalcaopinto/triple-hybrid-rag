# Review policy closure — 2026-09-07

Status: verification in progress. This is a bounded repair checkpoint, not
project completion or production certification. The full C01–C15 ledger remains
in `.omx/plans/finish-project-20260905.md`.

## Scope and behavior

- SSE tickets retain the original verified access-token expiration. Admission,
  first iteration, each event and idle intervals recheck the user's active state
  and tenant membership through fresh database sessions. Expiry/revocation ends
  delivery; database errors/timeouts fail closed. No session is retained between
  yielded events. Cancellation propagates after subscription/read-task cleanup.
- Ticket admission remains one-time and at most 30 seconds, capped by bearer
  expiry. Idle membership checks run every 15 seconds; a database check has a
  5-second timeout. This adds a database read per delivered event, so deployed
  concurrency and query budgets still require measurement. It does not introduce
  shared tickets, durable replay or HA support.
- Subscriber metrics aggregate all tenants for each existing channel label and
  reset on broker stop. No tenant labels or new dependencies were introduced.
- Login verifies passwords off-loop with a bounded worker admission gate. A
  cancelled caller retains its permit until hashing finishes. Missing accounts
  use a fixed dummy hash. Account/source quotas use Redis when configured and
  fail closed outside development; development memory is pruned and bounded.
  Source identity is the ASGI peer, not an arbitrary forwarded header.
- Manual and campaign outbound paths share tenant-scoped DNC, invalid-number,
  explicit consent, blacklist and WhatsApp permission checks before reservation
  or engine I/O. Omitting a lead ID or choosing a different matching lead cannot
  bypass a suppressed destination. Policy reads refresh ORM identities. Exact
  replay of a dispatched request retains its existing-call behavior; a changed
  effective fingerprint retains the idempotency conflict response.
- The root WhatsApp compatibility path reserves the session before provider I/O,
  rejects duplicate delivery without touching the original call, and releases
  only its own transport/session. Close has a five-second timeout; cancellation
  propagates after registry/session ownership release. This is not live Meta
  interoperability evidence.

## Regression evidence so far

- SSE authorization: eight original regressions failed before implementation.
  The ninth idle test initially had a cancellation-induced false pass; changing
  it to assert task completion before cancellation reproduced the defect too.
- Current actual-DB authorization suite: 15 passed, covering committed membership
  removal, disabled/deleted users, queued events, idle revocation/expiry, original
  JWT expiration, missing JWT expiry, admission-to-iteration revocation, database
  failure/timeout, fresh-session lifetime and authorized channel burst FIFO.
- Independent review reproduced an additional real ASGI disconnect defect which
  direct generator-cancellation tests had missed. Four regressions failed before
  repair: disconnect while waiting, disconnect during send, ASGI 2.4 send failure,
  and stale stop gauges. The installed Uvicorn advertises ASGI 2.3. The response
  now explicitly closes its owned generator, and local queue cleanup is shielded
  using the already-installed AnyIO cancellation infrastructure. Cancellation and
  client-disconnect exceptions still propagate where the ASGI response requires.
- The combined SSE authorization/ticket/delivery/metrics suite now passes all
  35 cases, including closed-iterator and completed-read-task assertions.
- Subscriber metric regression failed before repair (one reported versus three
  actual subscribers); the regression plus existing non-integration broker tests
  passed (10 passed, 4 integration cases deselected).
- Login focused checks passed 48 cases with two Redis opt-in skips; a separate
  owned Redis run passed all 15 login cases. Shared outbound regressions passed
  12 cases, with 24 campaign and 39 adjacent call/permission checks passing.
- WhatsApp ownership tests passed 11 cases; 42 related lifecycle/calling tests
  passed. Full root verification then passed 335 tests with five opt-in skips.
- Events mypy: 4 source files passed. Full root/backend Ruff and mypy passed
  (52 root and 101 backend source files), as did contracts and diff hygiene.
- Frontend evidence remains qualified: one full run timed out before the
  establishment fixture registered its browser function. No application assertion
  ran in that case. With the same explicitly configured Chromium 139 runtime,
  the focused rerun and all 54 frontend tests, TypeScript and production build
  passed without source changes. The first timeout's cause is not established.
- The integration fence now explicitly includes the two opt-in Redis login cases;
  29 release-input/fence regressions and offline lock freshness passed.

## Outstanding verification and release limits

The full backend and distributed integration gates and independent final
code/architecture reviews are running for this patch. Python release-image
coverage is being added separately; previous source/test passes cannot certify
those unfinished image checks.
No real provider calls, CRM mutations, commits, pushes or deployment were made.
Release snapshot/CI, image gates, onboarding/recovery, deployed provider/media/
CRM evidence, representative migrations/rollback and operational soak remain
open. The root WhatsApp path remains compatibility-only; local doubles do not
certify provider behavior.
