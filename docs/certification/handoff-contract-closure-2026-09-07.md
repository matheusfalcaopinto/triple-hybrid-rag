# Current-state review and handoff closure — 2026-09-07

## Assessment

The repository is a substantial, locally integrated product candidate. It is not
merely the old backend skeleton/frontend mockup, and it does not need a wholesale
rewrite. It is also **not production-ready**: contract/event delivery consistency,
release reproducibility, onboarding/recovery and live qualification remain open.

This checkpoint continues the full C01–C15 objective. It supersedes the browser
URL/permanent-queue-error status in the [preceding checkpoint](consolidation-closure-2026-09-07.md),
not its historical evidence or the broader completion requirements. Independent
code and architecture review both returned evidence; the final package-level
verification below is complete for this bounded patch.
Inspection is risk-focused, not an every-line audit or exhaustive security scan.

Checkout: branch `vector-rag`, HEAD
`2961acb77a092ac504241169e7d461eb23d12352`; 292 tracked changed paths, plus
substantial untracked implementation. That is a diff count, not a review count.
No commit, push, deployment, dependency change, live provider call or CRM write
was performed. The sibling engine was inspected but not edited in this batch.

## Closed locally in this batch

### Browser handoff endpoint boundary

The engine returns an engine-owned endpoint and engine handoff ID. The browser
must connect to the control-plane ticket proxy using the product handoff ID.

- [One response helper](../../backend/src/control_plane/api/routers/calls.py#L146)
  now returns `/api/v1/calls/handoffs/{product_handoff_id}/signaling`, or `null`
  when no usable media session/internal endpoint exists. Both the queue DTO and
  claim/renewal response builder use it.
- The engine endpoint remains [stored unchanged](../../backend/src/control_plane/api/routers/calls.py#L974)
  for internal forwarding; no frontend-specific URL rewrite was added.
- [The fake engine](../../backend/src/control_plane/services/call_engine.py#L358)
  now returns the same internal URL shape as the real engine, with a distinct
  engine handoff ID. It no longer conceals the boundary defect.
- [Backend regressions](../../backend/tests/test_handoff_browser_contract.py#L18)
  execute the actual request/claim path and HTTP adapter with relative and absolute
  engine URLs, plus fake mode. The three cases failed before the source change
  and pass afterward. They verify both public normalization and internal retention.
- [The rendered frontend test](../../frontend/frontend-mookup/tests/useWebRTCSignaling.browser.test.mjs#L172)
  verifies the actual opened WebSocket URL and its ticket, rejecting raw engine
  paths/IDs. Media/socket/peer APIs are controlled doubles, not live audio proof.

### Permanent queue errors

The [operator fixture](../../frontend/frontend-mookup/tests/operatorState.browser.fixture.tsx#L304)
now exercises `403`, checks the visible error, and waits 5.5 seconds to prove no
retry or five-second refetch follows it. Existing transient `503` recovery,
arrival/claim/expiry, tenant-switch and unmount coverage is retained.

## Remaining ranked findings

### HIGH / P1 — Published v2 artifacts are not an executable integration contract

**Confirmed:** [OpenAPI](../../contracts/call-engine/v2/openapi.yaml#L95) advertises
`/api/v2/ingest/call-events`; [application registration](../../backend/src/control_plane/app.py#L259)
exposes only the v1 ingest and replay routes. The v2 schema advertises
`call.handoff`, but [the shared event literal](../../backend/src/control_plane/schemas/ingest.py#L140)
rejects it. The v2 model also reuses v1 payload validation.

Fresh runtime probes establish three separate facts:

1. The published `fixtures/valid/call.created.json` is rejected for the extra
   `v1_compat` property. Removing that property still fails because `direction`,
   `status`, `from_e164`, `to_e164` and `agent_id` are absent from its payload.
2. A complete v2 `call.created` control with `meta/whatsapp` is accepted. Existing
   v2 support is partial, not wholly absent, and must be preserved.
3. A v2 `call.handoff` envelope is rejected with `literal_error`.

The [current contract test](../../backend/tests/test_p0_contract_domain.py#L33)
validates a permissive JSON Schema, not the runtime parser. Thus a green contract
test does not establish producer/consumer compatibility.

**Repair:** align OpenAPI, versioned strict payload models, actual routes, valid
and invalid fixtures, manifests, authentication and projection/replay tests.
Preserve v1 compatibility and reject malformed payloads. Do not broadly allow
extra properties merely to make the fixture pass.

The command side has the same artifact/runtime split: the actual client sends
outbound commands to `/v1/calls/outbound` and warm handoff to `/v2/handoffs/warm`,
whereas v2 OpenAPI advertises different v2 command routes. Current sibling v1
code does consume provider/channel metadata, so this is **not** a confirmed
Meta-to-Twilio misrouting finding. Align the published command surface to the
selected, actually implemented two-repository contract; do not switch the client
to advertised but unimplemented engine paths.

### HIGH / P1 — Handoff event delivery can leave a projection sequence gap

**Confirmed source path:** the sibling engine persists `handoff.requested` and
`handoff.fallback.transfer_requested` in
`hermes-call-engine/src/opencall_engine/api/calls.py:1465` and `:1563`.
Both consume engine sequence numbers but neither belongs to the publishable set
in `src/opencall_engine/contracts/call_engine_v1.py:592`. The publisher marks
them `unmappable` without delivery at `src/opencall_engine/contracts/publisher.py:38`.
Polling serializes the same facts through the generic `runtime.error` fallback
at `src/opencall_engine/contracts/call_engine_v1.py:295`.

The product [projects only a contiguous prefix](../../backend/src/control_plane/services/call_service.py#L518).
Consequently, a skipped handoff can hold later received events behind the gap:

`N−1 projected → N handoff not delivered → N+1 stored but not projected`

That cross-service failure consequence is an inference from confirmed executable
paths, not a claimed live incident. Its regression must exercise actual engine
handoff publication followed by a terminal event and product projection.

**Repair constraint:** delivery and recovery must use one stable representation
per event. The [inbox compares complete raw envelopes](../../backend/src/control_plane/services/call_service.py#L343);
publishing v2 `call.handoff` and replaying the same ID/sequence as v1 `runtime.error`
would conflict. Define explicit stream/version compatibility before changing
serialization. Preserve original call provider/channel; a PSTN caller does not
become a browser call merely because the operator uses WebRTC. Handoff phase is
an operational audit fact, not call completion/failure.

### MEDIUM / P2 — Operator UI cannot renew a consumed handoff ticket

**Confirmed source gap:** the proxy consumes its one-time ticket before connecting
to the engine. [The backend renewal endpoint](../../backend/src/control_plane/api/routers/calls.py#L1175)
exists, but the frontend service does not expose it; [Start WebRTC](../../frontend/frontend-mookup/src/pages/handoffs/HandoffsQueue.tsx#L145)
reuses the ticket in the original claim response. Normal successful claims become
`bridging`, while [the claim guard](../../backend/src/control_plane/api/routers/calls.py#L868)
accepts only `queued`/`claimed`, so clicking Claim again is not a recovery path
for the usual bridging state.

**Impact/inference:** a consumed/expired ticket or transient engine bridge failure
can strand the browser session until expiry/fallback. No live failure scenario was
executed. Add an explicit authenticated renewal/retry path with tenant/unmount
ownership, pending-state suppression, error visibility and a new ticket per
connection attempt. Preserve one-time consumption; do not make tickets reusable.
Acceptance must dynamically prove failed first connection, renewal and successful
second connection, plus expired handoff and unauthorized renewal rejection.

### Release blockers and architecture watchlist

- Essential release inputs remain untracked: root/backend `uv.lock`, frontend
  `package.json` and `package-lock.json`. Fresh `git ls-files --error-unmatch`
  checks reject all four, and `.github` is absent. Local builds do not establish
  a reproducible committed release. Preserve user work and resolve the intended
  repository before any publication.
- SSE/media/simulation tickets remain process-local; Redis fanout is real but
  transient. [Tickets](../../backend/src/control_plane/events/tickets.py#L83) and
  [best-effort post-commit callbacks](../../backend/src/control_plane/db/session.py#L26)
  require explicit single-API constraints or a proven shared/durable alternative.
  Do not equate this with a requirement for an unsolicited HA rewrite.
- Legacy runtime governance is repaired, but canonical loopback routing is not
  qualified across container/provider boundaries. Legacy service-role CRM tools
  are not the canonical org-scoped gateway and cannot be assumed multi-tenant safe.
- Invitations remain pending records; delivery/acceptance/expiry, reset and
  recovery are missing. Live Twilio/Meta, browser/Coturn, CRM, soak, restore,
  rollback and deployed alerts still need authorized, dated evidence.

## What is good, and where optimization belongs

- Preserve product/control-plane versus engine/provider/media ownership,
  tenant-scoped policies, command reservations before external effects, strict
  idempotency checks and explicit unavailable-capability responses.
- Preserve the repaired platform-only runtime provisioning and persisted-row
  guards, genuine aggregate establishment metrics, and queue/campaign readback.
- Campaign enrollment uses bounded database batches and conflict-safe insertion;
  do not replace it with per-lead queries. Frontend operational routes are lazy
  loaded. The current browser build measures 249,469 initial JavaScript bytes,
  800,378 total bytes and 53 chunks, with no eager operational modules. These are
  bundle measurements, not latency or concurrent-call capacity evidence.
- Optimize measured I/O/query/event-loop costs before cosmetic restructuring.
  Large calls/campaign modules and disabled frontend strict mode are maintenance
  risks; refactor one behavior-covered boundary at a time, not via a broad rewrite.
- Keep deliberately deferred external RAG, email/calendar/messaging and public
  MCP/SDK work visible, separate from launch requirements. Do not restore the
  intentionally removed embedded RAG implementation incidentally.

## Verification status

- Focused backend: **50 passed**, including three RED-before-GREEN cases.
- Root/backend Ruff and Mypy: **passed**, 52 root and 101 backend source files.
- Root gate: **343 passed, 8 opt-in skips**, with v1 manifest and whitespace
  checks passed. Tool validation returned no schema issues and an empty execution
  list; it did not invoke live tools.
- Shipped nginx isolated integration: **3 passed**.
- Release-input consistency: **passed**, explicitly not proof of a committed
  snapshot or release certification.
- Frontend final aggregate: **57 passed, zero failed/skipped**, in 67.00 seconds;
  TypeScript and production build passed on Chromium 139.0.7249.0.
- Frontend first aggregate: **56 passed, 1 failed**. The failure is a 30-second
  `useSSE.browser.test.mjs:124` fixture-initialization timeout; handoff URL,
  permanent-error queue and real isolated-API smoke passed. This intermittent
  failure reproduced in a different entrypoint in the original five-test SSE
  file (4 passed/1 failed). Eight instrumented bounded runs and the final full
  aggregate passed, but no root cause or remediation is established. Vite debug
  observed dependency scanning without an optimizer failure/reload. The new
  diagnostics have not yet captured a failing initialization.
- Full backend verification: **579 passed, 41 opt-in skips, 2 deprecation
  warnings**, in 644.07 seconds. These skip-marked PostgreSQL/Redis cases were
  not rerun through their opt-in targets in this batch.

Earlier engine862, PostgreSQL34, Redis45, product-engine9 and
release-image3 results belong to the preceding checkpoint. They are not new
post-patch full-system or live-certification evidence. No fresh uninterrupted
`all` run or post-patch release image build is claimed here.

No proxy-test containers or networks remained in the final name-filtered Docker
check. Eight scoped source/test hashes matched the earlier snapshot taken during
verification. No cleanup of user data, unrelated caches or running services was
performed in this batch.

## Changed files and simplification

Production source: backend calls router and call-engine client. Tests: new backend
handoff browser contract; frontend operator-state fixture/test and WebRTC fixture/test.
The SSE browser test additionally has diagnostic-only initialization failure
capture. Its production hook, fixture, Vite configuration, 30-second wait and
semantic assertions are unchanged. Documentation: this checkpoint, bounded plan
and aggregate ledger.

The change centralizes browser endpoint construction in one response helper and
removes the fake engine's product-route exception. No new dependencies, frontend
production rewrite or unrelated cleanup was introduced.

## Independent review disposition

- Code/spec/security lane: **REQUEST CHANGES**, 28 targeted files read, two HIGH
  artifact/runtime contract findings and one MEDIUM ticket-renewal finding. No
  blocker found in the narrow browser endpoint normalization patch. A separate
  follow-up approved the diagnostic-only SSE instrumentation without claiming
  that the flake was fixed.
- Architecture lane: **BLOCK for production**, while accepting the corrected
  browser proxy boundary. Outstanding concerns are executable contract drift,
  ticket/notification failure semantics and missing live/release qualification.
  The evidence supports process-local tickets and transient Redis fanout, not the
  blanket assertion that all cross-process realtime is absent. A constrained
  single-API deployment remains an explicit tradeoff, not a silent HA promise.
- Combined recommendation: **REQUEST CHANGES**. Both independent lanes are
  present; the authoring lane did not substitute for either. The synthesized
  findings above group related contract drift and include the separately mapped
  engine publication/sequence risk. Neither lane's file count is the repository's
  changed-file count or an exhaustive coverage claim.

The code-review skill caused independent two-lane review and retained the
production block despite the locally passing URL patch. The architecture design
advisory on v2 is a constraint map, not approval of an implemented migration.

## Closure order

1. Close the remaining intermittent fixture initialization failure using the new
   diagnostics; the final green run is not a root-cause fix.
2. Complete browser media ticket renewal/retry, and align versioned handoff
   delivery, recovery and strict ingest contracts across both repositories; test
   actual producer-to-consumer sequence continuity.
3. Complete selected onboarding/recovery and explicitly qualify or contain legacy
   compatibility; retain the entire C01–C15 ledger.
4. Capture a reviewable immutable two-repository release and mandatory CI gates.
5. Qualify that exact candidate with authorized live media/provider/CRM and
   operational scenarios. Local passing tests do not substitute for this step.
