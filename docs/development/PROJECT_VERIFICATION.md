# Project verification

The product is still a local candidate until its live certification requirements
are satisfied. A green test suite is not permission to place real calls or claim
production readiness. See [the readiness matrix](../certification/p1-readiness-matrix.md).

## Environments

- Root runtime: `.venv/bin/python`, installed from the root project and its `dev`
  dependency group. Use `uv sync --locked` for the repository's `uv.lock`
  resolution; include that currently uncommitted lockfile in the release snapshot.
  The supported Pipecat API generation is `>=1.7.0,<2`; do not use the old `venv`.
- Backend: `backend/.venv/bin/python`, installed from `backend/.[dev]`. This is a
  separate package; do not use the root interpreter to infer backend readiness.
- Frontend: run `npm ci` in `frontend/frontend-mookup`. Browser tests require a
  provisioned Playwright runtime and Chromium. If those are outside module/browser
  discovery, set `PLAYWRIGHT_MODULE_PATH` and `CHROME_EXECUTABLE_PATH` explicitly.
  Missing browser tooling must fail the browser gate, not silently skip it.
- OpenCall: a separate checkout with its own development environment. Set
  `OPENCALL_ROOT` and `OPENCALL_PYTHON` when not using the sibling
  `hermes-call-engine/.venv` location. Product ownership remains in this repository;
  provider placement, media and lifecycle ownership remain in OpenCall.

The verification script also accepts `VOICE_AGENT_PYTHON` and `BACKEND_PYTHON`
overrides. No real provider credentials are needed for local/fake tests.

## Staging input validation

Validate staging inputs before any deploy step:

```bash
bash scripts/staging_validate.sh --env-file /path/to/staging.env --compose infrastructure/staging/docker-compose.yml --dry-run
```

The shell wrapper delegates to `scripts/staging_env_validate.py`, which uses the
Python standard library and `docker compose config --format json` to inspect the
effective Compose environment. It validates required keys, duplicate env keys,
placeholder values, minimum secret length, boolean/integer shapes, HTTPS public
URLs, TURN settings and effective rendered Compose secrets. It does not source
the env file, print secret values, start containers, deploy services or certify
live providers. Ordinary root tests exercise this path with a Docker executable
stub; the staging operator path still requires a real Docker Compose renderer.

## Executable gates

For the manual no-publish CI scaffold, immutable checkout/input checks and
provisioning boundaries, see [Candidate CI](CANDIDATE_CI.md). Its wrapper invokes
the same `all` target; local wrapper tests are not proof of a hosted all-gate run.

From this repository root:

```bash
bash scripts/verify_p0_p1.sh root
bash scripts/verify_p0_p1.sh backend
bash scripts/verify_p0_p1.sh frontend
bash scripts/verify_p0_p1.sh static
bash scripts/verify_p0_p1.sh integration
bash scripts/verify_p0_p1.sh opencall
```

`all` (also `make verify`) runs these gates and fails when a required gate fails.
The static target runs all four root/backend lint/type checks even if one fails,
preserving their diagnostics. It does not baseline or suppress outstanding errors.
Root mypy covers `src`, `scripts`, and `tool_tests`; `make type` uses the same
scope. Backend mypy remains a separate check of its own `src`. These source gates
do not imply strict typing of every pytest file. Root Ruff covers `src`, `tests`,
`tool_tests`, and `scripts`; backend Ruff runs from the backend package.

The frontend target runs every test, including rendered browser hook regressions
and the full-app browser smoke, then TypeScript and the production build. `npm
test` uses `--test-concurrency=1` for deterministic file execution order; the
existing browser lock also prevents overlap between separate test processes.
This is conservative scheduling, not proof of an earlier timeout's root cause.
The product smoke records its Chromium version and reports pending request
methods, paths and resource types on timeout, excluding query strings/fragments.
The five-second settle limit and strict error checks are unchanged. Login/reload
waits for the lazy destination content, not merely the authenticated shell. CSV
import waits for its real post-submit navigation rather than issuing a duplicate
navigation that would abort the lead-list request.

The smoke uses real local backend APIs, an isolated migrated/seeded SQLite database,
a production frontend bundle, and fake/disabled external services. It checks
authentication, core operational screens, quoted/multiline CSV import and lead
pagination. API-key creation, disable/enable, rotation and revocation are driven
through the UI with API readback, secret-once checks and old/disabled/revoked
credential rejection. The reports flow downloads real CSV data and rejects
cross-tenant export. Analytics totals are compared with persisted call rows for
multiple report periods. Dashboard 24h/7d/30d controls are checked against the
tenant-scoped call-volume API, including zero-filled bucket counts and rendered
totals. The chart uses UTC calendar buckets including the current hour/day, not
an exact rolling duration ending at the current minute.

API-key list responses are deliberately delayed while still coming from the real
API. After each mutation, the smoke waits for the rendered prefix/switch state
and pending requests, not only an out-of-browser database readback. This prevents
the test's next toggle or navigation from racing the UI's asynchronous refetch.

Tenant workflow coverage creates a second establishment and membership through
the real API, then verifies the same account as admin in A and viewer in B.
The native selector is exercised through confirmation cancel/accept and actual
keyboard input, including selection persistence, invalid-ID fallback, automatic
membership refresh after UI creation, resource ownership and mutation-pending
switch denial. A genuine A lead response is held until B data is visible and
then delivered unchanged; do not wait for all requests while deliberately
holding that response. Each navigation has its own bounded SSE diagnostic phase.
Rendered creation/download fixtures separately test failure, GET-only recovery,
duplicates, unmount and stale completions with explicitly controlled APIs.
Shared JSON/Blob client regressions cover current/stale-token 401 ownership
and preservation of plain-text upstream HTTP errors.

Membership administration uses canonical `/establishments/{id}/users` APIs.
Establishment lists/overviews are account-wide authorized reads independent of
the selected workspace; viewing them does not change that selection.
The product smoke creates a dedicated tenant for role/remove/re-add checks so it
does not destroy the shared operator fixture's default membership. It verifies
other tenant access survives removal, pending records do not create members, and
viewers see no write controls. The rendered membership fixture separately covers
last-admin conflicts, confirmation cancellation, failed writes/input retention,
superuser/viewer behavior and GET-only recovery after changing one's own access.
The zero-membership global-superuser case validates the real route tenant and
explicit global-administration warning without creating a workspace selection.
Ordinary mismatched-tenant routes still issue no member reads or writes.
See [the uniqueness upgrade preflight](../runbooks/membership-uniqueness-upgrade.md)
before applying the membership constraint to a non-disposable database.

The rendered SSE tests cover terminal-event KPI/chart invalidation, bounded transient
ticket retries, permanent-error gates, exhaustion/manual reset and stale timers
across tenant changes, disable and unmount. A deterministic terminal-event race
holds initial transcript and recording responses across the event, then releases
the old transcript alone: its own follow-on read must recover without waiting
for the recording. Settling initial reads after observer unmount must not replay.
These and the `useWebRTCSignaling`
browser tests cover hook lifecycle behavior only. The WebRTC test uses fake `getUserMedia`, `WebSocket` and
`RTCPeerConnection` implementations to verify stale async media, socket, signal,
track, engine-error and cleanup paths. It does not use a real microphone, open
real WebRTC media, validate TURN/Coturn, certify live calling or prove deployed
media interoperability.

The rendered agent-test lifecycle fixture separately delays and rejects simulation
creation, text turns and voice-ticket requests across route changes and unmount.
It verifies route-owned pending/error state, no stale follow-on POSTs, handled
rejections, preservation of a newer draft, same-route create coalescing and media
cleanup. Its pending-deadline case exercises GET polling and disabled text/voice
actions using a bounded test clock; production uses the server's stored deadline.

`simulationDurability.browser.test.mjs` additionally uses an isolated real local
API and migrated SQLite database with a controlled fake engine. It covers lost
create replies, GET-only unknown-key recovery, pending create/turn A→B→A route
reentry, explicit-new identity retention, scoped opaque browser storage and
uncertain-history lockout. Counters check actual fake engine dispatches and
stored tool audits. This is not live media or provider/CRM certification.

Simulator PostgreSQL races require the explicit opt-in gate, not SQLite success:

```bash
cd backend
RUN_POSTGRES_MIGRATION_INTEGRATION=1 .venv/bin/python -m pytest \
  tests/test_agent_simulations_postgres.py \
  tests/test_simulation_voice_authorization.py \
  tests/test_tool_gateway_postgres.py \
  tests/test_session_transactions_postgres.py -q
```

Use the isolated environment and disposable-fixture capacity/ownership checks in
[simulator durability evidence](../certification/simulator-durability-2026-09-07.md).
Ordinary backend runs skip these integration cases. The gate includes overlapping
expired POST replay and GET recovery; green unrelated concurrency tests do not
rule out parent/turn row-lock inversion. Durable control-plane history does not
restore engine conversation context or make voice retries safe.

Simulation voice authorization has a separate real SQLite/PostgreSQL matrix in
`test_simulation_voice_authorization.py`, also mandatory in the integration gate.
It checks ticket-user authority, exact current media/state, cross-tenant denial,
post-handshake and per-frame checks, idle revocation, transaction-release timeouts
and cancellation cleanup. Current `active` and `ready` simulation states are
supported; a completed operation's deadline is not a voice-session expiry.
The HTTP signaling proxy rechecks durable scope with short-lived DB sessions;
the fake no-media path checks fresh admission only. These tests use inert socket
peers and do not certify negotiated WebRTC, live providers, throughput or a
provider-side hangup after authorization is revoked. See
[the scoped authorization evidence](../certification/simulation-voice-authorization-2026-09-12.md).

The agent browser flow creates a shell and draft, explicitly publishes versions,
rolls back, and checks persisted state through the API. It covers malformed policy
422 responses with retained input, `null` (default reads) versus `[]` (deny-all)
policy round trips, and operator read-only configuration/API denial. Saving a
draft or write-enabled policy does not enable the global live-provider/CRM gates.
Responsive checks measure 15 route/tenant states at 390/768/1440px and reject document/root/main
overflow clipping. The dashboard additionally activates its tooltip before
resizing, verifies resized chart geometry and checks visible tooltip containment.
Screenshots wait for the chart stroke and capture from the scroll origin.
The inspected phone/tablet/desktop captures preserve the existing style. The
separate range/data-readback checks establish the bounded chart contract; neither
those checks nor the screenshots certify full-product accessibility or live data.

The integration target explicitly opts into isolated Docker checks:

- Apply generated PostgreSQL migration SQL and upgrade legacy WhatsApp rows.
- Check campaign-wide concurrency and rate limits across independent PostgreSQL
  transactions with a deliberately held-open fake dispatch. Enrollment row locks
  alone are insufficient proof that campaign-wide limits are respected.
- Verify durable campaign reservations before engine I/O, zero command sends on
  reservation commit failure and pause/cancel responsiveness for preleased work.
- Preserve terminal/event-advanced call state when an engine acceptance arrives
  late, using independently committed sessions rather than only SQLite helpers.
- Verify CRM audit reservation visibility and no repeated external write after
  finalization rollback or uncertain replay. Explicit uncertainty must remain
  constructible after ORM rollback expires live objects.
- Verify a real HTTP CRM write response timeout is persisted as uncertain across
  independent PostgreSQL sessions, and replay sends no second mutation. Separate
  concurrent gateway read/write tasks must not share mutation-stage state. Check
  destination `ON CONFLICT` against the actual CRM index definitions, not only a
  mock HTTP transport. See [CRM write reconciliation](../runbooks/crm-write-reconciliation.md).
- Run the canonical CRM adapter against isolated PostgreSQL and the shipped
  PostgREST13 image over real HTTP. Check scoped customer/fact/task reads and
  writes, same-phone/key organization separation, unchanged rows on rejected
  foreign-organization updates, and destination idempotency. The fixture uses
  synthetic service-role credentials and rewrites the `/rest/v1` prefix in a
  test transport; it is not deployed Supabase ingress, RLS or identity certification.
- Verify fallback reservations and original destination/attempt audits survive
  final-commit failure, with no blind redispatch after expired/missing leases or
  attempt exhaustion. Independent-session races cover changed ownership, stale
  controls, concurrent recovery, changed CRM bindings and terminal-call protection.
- Verify warm-handoff reservation visibility and no open product transaction
  during engine I/O. Independently committed decline/cancel and changed claim or
  operator work must survive both late success and late error. Lost-claim results
  retain reconciliation evidence and issue no ticket. Reservation/result commit
  failures and same-operator replay retain the original command identity. These
  tests use a delayed fake engine against actual migrated PostgreSQL; they do not
  certify bridge teardown, reassignment, producer continuity or live media. See
  [warm-handoff reconciliation](../runbooks/warm-handoff-reconciliation.md).
- Verify media ticket ownership and signaling revocation against independently
  committed handoff/operator/user/membership/call changes. SQLite and actual
  PostgreSQL cases cover session/media replacement, connect-time races, idle
  revocation, per-message checks, authorization read failures/timeouts and proxy
  task cleanup. Valid bridging/connected operators, admins and superusers remain
  supported. These are product signaling checks with an in-process engine double,
  not proof that an established WebRTC audio bridge is torn down.
- Run `backend/tests/test_engine_signaling.py` and
  `backend/tests/test_readiness_signaling_boundaries.py` for the engine service
  bearer's destination boundary. Both actual proxy entrypoints use disposable
  loopback WebSocket servers: initial requests carry the inert bearer; HTTP
  300/301/302/303/307/308 responses cause no redirected request at either the
  same-origin path or second listener. Direct authenticated offer/answer forwarding
  must still succeed. No provider/CRM traffic or Docker is needed. Keep this gate
  on websockets upgrades because the no-redirect adapter uses a library hook.
- Verify call replay waits on an actual PostgreSQL row lock, then reads the
  complete newly committed history before resetting the projection. Cover a
  concurrently filled sequence gap, terminal/artifact consistency, repeated
  replay and unchanged raw envelopes. Separate local tests cover missing
  projections and rollback after identity conflicts.
- Serialize agent publish/publish and publish/rollback across independent
  PostgreSQL transactions, including a preloaded stale ORM identity. Ordinary
  SQLite API tests cover tenant/admin denial and a corrupt cross-agent active
  pointer; they do not prove PostgreSQL row-lock behavior.
- Serialize concurrent membership additions, removals and role demotions so
  memberships remain unique and one administrator remains. Reject an actor whose
  cached membership was demoted by another transaction.
  The post-lock authorization check must read current database state, not reuse
  an authentication-loaded ORM identity.
- Reject membership uniqueness upgrades with historical duplicates without
  deleting rows or advancing the revision; reject direct duplicate insertion
  after a valid upgrade.
- Verify reporting UTC buckets while the PostgreSQL session uses non-UTC
  timezones, including a fractional-offset timezone. SQLite-only tests do not
  establish production database timezone behavior.
- Exercise ordinary HTTP and a WebSocket `101`/message roundtrip through the
  shipped nginx configuration.
- Run the real product and sibling OpenCall apps over local HTTP, each with a
  separately migrated PostgreSQL database. Authenticate, dispatch a fake-provider
  call, verify persisted engine state, replay the product command, ingest/replay
  engine events and read back the product projection. This requires the separate
  engine checkout/environment; it is not a live-provider or media test.
- Run campaign worker ticks in separate product subprocesses against that real
  HTTP engine and PostgreSQL fixture. Check pause/resume, active-call concurrency,
  the rolling one-minute rate limit, genuine fake-engine terminal-event replay,
  and cancellation of future work without ending an active call. This invokes
  the production tick service, not all loops in the full worker startup.
- Deliver Redis events between independent broker instances, including tenant
  isolation and failure/lifecycle checks.
- Enforce shared API-key quotas across independent Redis-backed limiter instances
  and fail closed on Redis outage outside development. Concurrent requests and
  repair of existing quota keys without expiry are exercised against real Redis.
- Enforce shared login quotas across independent Redis-backed limiter instances
  and repair existing account buckets without expiry against real Redis.

Ordinary Python suites skip these Docker cases. Report that distinction. Temporary
containers use test-owned names and must be cleaned up even when setup fails.
Never point migration tests at an existing application database.

`backend/tests/test_postgres_cleanup.py` protects the shared PostgreSQL startup
cleanup, four migration finalizers and six account/agent/outbound/report/campaign
fixture owners. Fast regressions inject construction, migration, body, disposal
and removal failures without Docker. The integration target also runs three
cached-image proofs for normal exit, body failure and startup failure, recording
the exact container and anonymous volume identities before checking their absence.
Removal failure fails a successful test; while another exception is active it
attaches a diagnostic note and retains that primary failure, independent of
warning filters. This is exact-owned fixture
cleanup, not stale-resource recovery or permission to prune existing volumes.

The product-engine harness starts both apps from a temporary directory with an
explicit environment, blank real-provider credentials and disabled media/tool
integrations. HTTP probes bypass environment proxies. Missing opted-in
prerequisites fail the gate rather than silently skipping it. Ordinary root runs
still execute the harness's fast prerequisite/partial-startup cleanup tests.

Docker tests use `--pull never`: provision the images named by the test fixtures
before running the integration gate. A missing image is a failed opted-in gate,
not permission to download dependencies or skip verification.

## Supported realtime topology

The API and separate worker must use the same `REDIS_URL` for cross-process event
fanout. Local in-memory mode is appropriate only when cross-process delivery is
not needed. Redis pub/sub is transient: it does not replay events missed during
a disconnect or provide a durable outbox. Fallback notifications are dispatched
after a successful database commit; notification failure does not undo that
committed command. Clients recover authoritative state through API reads.

SSE and browser-media tickets remain process-local. Use one API process/replica;
shared Redis event delivery alone does not make ticket issuance/consumption or
the overall product HA-ready.

## Release prerequisites still separate from these gates

Live Twilio/Meta media, browser/Coturn relay, CRM writes, campaign soak, production
readiness and rollback need their own dated evidence and explicit external-action
authority. Keep live feature switches off until approved for that specific test.

The 2026-09-05 inspection found `origin` pointing to a repository named
`triple-hybrid-rag`, not the voice-agent project. Confirm the intended release
repository before changing remotes, publishing CI, pushing changes or promoting
images. No remote change is part of the local verification script.
