# Current source review — 2026-09-07

## Executive assessment

This is a working local product candidate, not merely a frontend mockup or backend skeleton. The implementation has meaningful transactional, authorization, browser-lifecycle, and regression-test coverage. It is not yet a coherent production release.

Final recommendation: **REQUEST CHANGES**. Independent architecture: **WATCH** for development merge, **BLOCK** for production. Ten consolidated review items follow: four HIGH (two conditional on multi-worker/legacy usage) and six MEDIUM. Missing product features and release evidence are listed separately rather than inflated into bug counts.

The highest-value work is contract and recovery completion, followed by onboarding and release reproducibility. A rewrite, a new framework, or a broad cleanup would add risk before those seams are closed.

Review scope: current working tree, including untracked implementation, tests, migrations, contracts, deployment files, and the active frontend. The sibling OpenCall checkout was inspected only at integration boundaries. This is risk-weighted source review, not a claim that every line or every security property was audited.

Snapshot: branch `vector-rag`, HEAD `2961acb77a092ac504241169e7d461eb23d12352`; 292 tracked paths changed, 16,462 insertions and 46,180 deletions. Much of the deletion is intentional removal of embedded RAG. There were 5,437 untracked paths at inventory time: 5,066 under `.omx`, with 246 remaining after excluding `.omx`, `.omo`, `.sisyphus`, and `backend/pytest-of-matheus`. Do not mistake generated orchestration files for thousands of product modules.

An earlier implementation task was stopped when this review began. Its partial changes remain in the frontend calls service/hooks/barrel, `HandoffsQueue.tsx`, and the WebRTC browser fixture. They were not reverted or represented as a completed repair. No new source fix, dependency change, commit, deployment, or live provider/CRM action was performed by this review.

## Findings and closure criteria

### R01 — HIGH: handoff events can leave a permanent projection gap

The engine persists warm and fallback handoff markers, but its publishable-event allowlist excludes them. The publisher marks them `unmappable` without sending them. The product requires contiguous sequences and stops projecting at a gap. A later terminal event can therefore exist in the inbox while the product call remains non-terminal.

Evidence: [engine warm marker](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:1465), [fallback marker](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:1563), [publisher gate](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/publisher.py:38), [event allowlist](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/call_engine_v1.py:592), [product sequence gate](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:521).

Fix: converge publish, fetch and replay representations, preserve immutable event ID/sequence/raw-envelope identity, and recover only the known skipped marker types. Do not broadly rewrite historical envelopes or weaken the contiguous-sequence invariant.

Done when: a producer-to-consumer regression executes call creation → handoff → terminal event, verifies terminal projection and campaign reconciliation, and repeats delivery/replay without conflicts. Cover old stored rows and rollback/version compatibility.

### R02 — HIGH: the published v2 contract is not executable as documented

The contract advertises `/api/v2/ingest/call-events`, but the app registers only the v1 ingest path. The v2 event schema advertises `call.handoff`, while the runtime event literal excludes it. The provided valid v2 fixture also fails the runtime parser.

Evidence: [advertised endpoint](/mnt/nvme1tb/repos/voice-agent-v5/contracts/call-engine/v2/openapi.yaml:95), [actual registration](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/app.py:239), [event vocabulary](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/schemas/ingest.py:140), [v2 validator](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/schemas/ingest.py:323), [fixture](/mnt/nvme1tb/repos/voice-agent-v5/contracts/call-engine/v2/fixtures/valid/call.created.json:17).

Fresh reproduction: inspecting `create_app().openapi()` finds only `/api/v1/ingest/call-events` and its replay route. Passing the advertised valid v2 fixture to `CallEngineEventEnvelopeV2.model_validate` returns `v1_compat: extra_forbidden`.

Fix: choose the supported wire contract, then align routes, OpenAPI, JSON Schema, Pydantic models, fixtures, client and engine. Validate fixtures through the actual handler/parser, not only a permissive JSON Schema. Keep v1 compatibility explicit rather than silently changing its vocabulary.

### R03 — HIGH for multiple workers: tickets are still process-local

SSE, handoff and voice-simulation tickets are stored in local dictionaries. Redis supports event fanout and rate limiting, but does not share these tickets. Issuing on worker A and consuming on worker B fails; restart also loses outstanding tickets.

Evidence: [store contract](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:1), [SSE store](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:94), [handoff store](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:212), [simulation store](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:277).

Fresh isolated check: a ticket from one `HandoffMediaTicketStore` is rejected by a second store and accepted by the original store. This proves local-store isolation, not a deployed multi-worker test.

Fix: either enforce a documented single-process topology for the candidate, or implement shared atomic single-use consumption with TTL, tenant scope, revocation and outage behavior. Sticky routing alone does not provide restart recovery.

### R04 — MEDIUM: reconnecting SSE does not reconcile missed call updates

Fanout is best effort: full subscriber queues drop messages; the stream has no replay cursor. The frontend reconnect callback only marks the connection connected. Call list/detail queries have no periodic refresh, and window-focus refresh is disabled. A missed terminal/artifact event can leave an open calls page stale after the socket reconnects.

Evidence: [drop behavior](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/broker.py:248), [stream format](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/sse.py:178), [reconnect callback](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useSSE.ts:264), [call queries](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useCalls.ts:56), [query defaults](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/main.tsx:14).

This is UI recovery risk, not loss of the durable database event inbox. Dashboard and handoff polling provide partial recovery for their own screens.

Fix: reconcile tenant-scoped snapshots on connection/reconnection and after detected gaps; add durable cursor replay only where the product needs every intermediate event. Test disconnection during call completion followed by successful reconnect without navigation/reload.

### R05 — HIGH if enabled: legacy CRM tools are not a multi-tenant boundary

The standalone legacy runtime's customer lookup searches service-role-visible records without an organization predicate, and customer creation chooses the first organization. Its textual knowledge lookup also has no organization predicate. Customer reads are reachable through call prefetch and post-call persistence. Candidate write tools are hidden by default, so the creation risk requires explicitly enabling them. These paths are separate from the newer tenant-scoped control-plane tool gateway.

Evidence: [customer lookup](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_customer.py:38), [customer creation](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_customer.py:137), [knowledge query](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_knowledge.py:56), [governed gateway binding](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/tool_gateway.py:375).

Fix: keep this legacy path quarantined from shared multi-organization CRM data, or derive organization identity server-side for every read/write and move calls through the governed gateway. Add same-phone/two-organization read and write regressions. Do not infer tenant isolation from a tool authorization or rate-limit key.

### R06 — MEDIUM, disabled legacy mode: Twilio routing is not a usable integration

The legacy control-plane router inserts a query string containing raw `&` into an XML attribute. A normal generated response fails XML parsing. It also converts the stored loopback runtime URL directly into a provider-facing WebSocket address and uses `/ws/twilio`, while the root runtime defaults to `/media-stream`.

Evidence: [TwiML construction](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/twilio_router.py:125), [loopback runtime URL](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/runtime_manager.py:143), [runtime default](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:70), [default-disabled guard](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/security.py:16).

Fresh reproduction: `ElementTree.fromstring()` rejects a normal generated response with `not well-formed (invalid token): line 4, column 74`.

Fix: retire this compatibility path or separately define reachable internal-control and public-media endpoints, use an XML builder, and satisfy the runtime's actual media-session authentication contract. Keep it disabled until an enabled-mode integration test proves the whole path. This is not a claim that the active OpenCall Twilio path has the same defect.

### R07 — MEDIUM: normal event ingestion repeatedly loads complete call history

Every normal projection first loads all inbox events for the call, then skips already-projected sequences. With n arriving events, cumulative materialization and iteration grows quadratically even when events arrive in order. Long transcript/tool-heavy calls pay increasingly for old history.

Evidence: [normal projection](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:506), [unbounded history query](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:592).

Fix: lock/read the projection watermark and fetch only the pending suffix in normal ingest; retain the full-history query for explicit replay. Preserve concurrent first-event handling and out-of-order gap semantics. Verify query/row-count growth and benchmark representative long calls. The complexity follows from source; no production latency measurement was performed.

### R08 — MEDIUM: legacy tool timeout is not side-effect cancellation

Synchronous tools run in a thread behind `asyncio.wait_for`. The timeout returns failure, but it cannot terminate the running thread. An enabled write/send may finish after the caller sees a timeout, making blind retry unsafe.

Evidence: [thread dispatch](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:487), [timeout response](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:511), [existing response-time test](/mnt/nvme1tb/repos/voice-agent-v5/tests/test_tool_policy.py:121).

Fix: bounded provider-native deadlines, idempotency and reconciliation for side effects, and an explicit unknown-completion response when cancellation cannot be established. Test delayed completion after timeout rather than asserting only that the wrapper returns quickly. Default-disabled candidate write tools limit immediate exposure; they do not solve the semantics when enabled.

### R09 — MEDIUM: tool discovery breaks test/module identity

Tool discovery replaces `sys.modules` entries with new module objects. CRM tests retain functions imported from the earlier module but patch the newer module's client getter. Their mock no longer controls the function under test, making focused test order significant and potentially allowing ambient configuration to escape test doubles.

Evidence: [module replacement](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:153), [retained function imports](/mnt/nvme1tb/repos/voice-agent-v5/tests/test_crm_customer.py:11), [mock target](/mnt/nvme1tb/repos/voice-agent-v5/tests/test_crm_customer.py:23).

The independent runtime reviewer reproduced failures when `test_tool_policy.py` precedes `test_crm_customer.py`, despite the full root suite passing in its default order. The leader independently repeated this with `SUPABASE_URL='' SERVICE_ROLE_KEY='' SUPABASE_USE_STUB=false`: ordered pair **6 failed, 11 passed**; CRM file alone **7 passed**. Errors were `Supabase is not configured`, proving mocks were bypassed without requiring real credentials or network access. Fix by preserving normal import identity for package tools, and add an ordering regression plus an explicit no-network fence for unit tests. Do not paper over the failure by requiring one lucky test order.

### R10 — MEDIUM, unfinished patch: new handoff recovery regressions never run

The partial ticket-renewal patch defines retry, stale-response and authorization-failure fixture helpers, but neither exports them to `window` nor invokes them from the aggregate runner. The current test assertions therefore do not exercise those new scenarios, despite the code being type-clean and the existing suite passing.

Evidence: [retry helper](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/useWebRTCSignaling.browser.fixture.tsx:949), [stale helper](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/useWebRTCSignaling.browser.fixture.tsx:986), [failure helper](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/useWebRTCSignaling.browser.fixture.tsx:1020), [test runner](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/useWebRTCSignaling.browser.test.mjs:172).

Fix: finish wiring and asserting the scenarios, including first-attempt failure followed by a fresh ticket, delayed renewal after tenant/claim/unmount changes, double-click suppression and visible forbidden/expired errors. This is explicitly an interrupted work item, not a claim that a completed repair regressed.

## Product completeness, not all bugs

| Area | Current assessment | Remaining completion evidence |
| --- | --- | --- |
| Auth, profile, tenant selection, existing-user membership | Substantial operational implementation | New-user onboarding and account recovery |
| New-user invitations | Stores a pending invitation; UI honestly says no email/acceptance | Delivery, acceptance, replay/expiry, account creation and revocation |
| Password recovery | Explicitly unavailable, returns capability error | Token lifecycle, delivery, reset, abuse controls and browser flow |
| Agents and versioning | Config/version/publish/rollback and simulation surfaces exist | Live selected-engine/model qualification |
| Calls, artifacts, campaigns | Durable reservations, event inbox/projection, bounded enrollment and reconciliation | Handoff continuity, external failure semantics, live pacing/media/artifacts |
| Browser handoff | Correct control-plane proxy boundary; partial ticket-renewal patch | Wire and execute new retry/stale/authorization regressions; real browser/Coturn takeover |
| CRM tools | Governed control-plane binding, allowlist and audit/idempotency path exist | Real tenant binding/read/write and uncertainty recovery; legacy isolation |
| Reports, CSV, API keys | Operational API/UI flows with local coverage | Representative production volume, deployed quotas and data verification |
| External RAG | Deliberately removed/not integrated | Explicit separate future scope; not a reason to restore deleted packages |
| Email, calendar, WhatsApp messaging, external MCP, billing | Deferred/unavailable product surfaces | Decide launch scope; do not count dormant helpers/mockups as delivered features |

Concrete onboarding evidence: [invitation only persists](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/users.py:195), [honest UI disclosure](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/establishments/EstablishmentMembers.tsx:125), [password reset unavailable](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/auth.py:154), [capability registry](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/capabilities.py:152). OpenAPI inspection finds no invitation-acceptance endpoint. Unrouted old `ForgotPassword.tsx` mockup text is not evidence of an active recovery flow.

## What is good and worth preserving

- Platform-owned runtime provisioning now rejects tenant-admin creation and no longer accepts caller image/environment overrides. Drain/resume only updates state after acknowledgment. These older findings are fixed in current source: [provisioning](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:114), [drain](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:275).
- Browser-facing handoff URLs use the control-plane proxy; unsupported/fake media fails closed rather than pretending to forward media: [proxy](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/calls.py:1110).
- Campaign reservations commit before engine I/O, preserving recoverability; enrollment is batched and uses conflict-aware inserts: [transaction boundary](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/campaign_service.py:651), [batching](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/campaign_service.py:167).
- Authentication work is offloaded behind bounded concurrency, and production/staging login limiting fails closed without Redis: [password verification](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/auth/jwt.py:31), [limiter](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/auth/login_limiter.py:41).
- Event inbox/projection writes precede broker publication; SSE rechecks access and cleans up owned consumers. Do not replace these invariants with best-effort callbacks: [ingest](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/ingest.py:61), [SSE](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/sse.py:166).
- The frontend has tenant-aware state, stale-response guards, lazy routes, real isolated-backend browser smoke coverage and guarded WebRTC command state. Current measured JS: 249,469 initial bytes, 801,552 total bytes, 53 chunks; no eager operational modules. These are bundle bytes, not network-transfer or user-latency measurements.
- Docker builds consume lockfiles, use pinned base images and non-root application users. The nginx configuration forwards WebSocket upgrades and disables API buffering. Those are useful release ingredients, not release certification.

## Optimization and maintainability priorities

1. Fix incremental ingest history loading before low-impact frontend micro-optimizations.
2. Preserve existing bounded password work, batch enrollment, SQL aggregates, capped CSV exports and route splitting. Profile before adding caches or new infrastructure.
3. Benchmark end-of-user-turn → first audio, interruption → output clear, tool latency, ingest lag and campaign dispatch lag at p50/p95/p99 under representative concurrency. Local unit tests do not establish voice latency or capacity.
4. After behavior is protected, split the 1,896-line calls router by handoff/media/outbound/artifact responsibility, and separate the 1,602-line campaign service's dispatch, lease and reconciliation responsibilities. Large file size is maintenance pressure, not by itself a defect.
5. Refresh stale `AGENTS.md`/README claims that describe the backend as a skeleton, migrations as missing, the frontend manifest as absent, and SSE as token-in-query/in-memory-only. The present architecture is more mature and more nuanced.

## Release coherence

Essential lockfiles, the frontend manifest, contracts and all current Alembic revision files remain untracked. The local release-input checker passes, but explicitly does not prove a committed release snapshot. No checked-in `.github` CI workflow was found.

Evidence: `git status --short` and `git ls-files` for release inputs; [checker scope](/mnt/nvme1tb/repos/voice-agent-v5/scripts/release_inputs.py:1), [root locked build](/mnt/nvme1tb/repos/voice-agent-v5/Dockerfile:11), [frontend locked build](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/Dockerfile:5).

Closure: select the supported launch scope and topology, preserve intentional RAG removal, review/track intended source and release inputs, exclude generated state, add no-publish CI using canonical gates, and certify a specific product/engine/image/config snapshot. Do not commit the entire dirty tree blindly or change/publish to a remote as part of this review.

## Verification in this review

| Check | Result |
| --- | --- |
| Root suite | 343 passed, 8 opt-in skips, 15 warnings |
| Root order-isolation probe | 6 failed, 11 passed for policy → CRM; CRM alone 7 passed, with Supabase credentials explicitly cleared |
| Root tool validator | No schema issues; `results: []` means no live tool execution |
| Frontend | 57 passed, no skipped tests; TypeScript and production build passed |
| Python static | Root/backend Ruff passed; mypy passed for 52/101 source files |
| Release-input consistency | Python locks current, npm direct manifest/lock agreement passed |
| v1 manifest and whitespace | Passed |
| Actual v2 fixture/parser compatibility | Failed as described in R02 |
| Legacy TwiML XML parse | Failed as described in R06 |
| Cross-store media ticket consumption | Rejected outside issuing store, as described in R03 |
| Full backend suite | 579 passed, 41 opt-in skips, 2 warnings; 528.40 seconds |

The new frontend retry/stale/failure fixture helpers are not exported or called by the current test runner. Therefore the 57 existing passes do not certify that unfinished retry repair. See [helpers](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/useWebRTCSignaling.browser.fixture.tsx:949) and the fixture's final `window` registrations.

The independent code lane additionally passed two targeted ingest/replay tests, TypeScript and eight static SSE tests. Its browser invocation lacked Playwright discovery and failed 11 browser cases for tooling availability; this is not counted as 11 product failures. The leader's complete 57-test frontend run used the provisioned Playwright/Chromium paths, including actual browser tests, and passed.

Not run in this review: opt-in PostgreSQL/Redis/product-engine/proxy integration suites, sibling engine full suite, fresh image builds, live Twilio/Meta/Coturn/CRM calls, security penetration testing, dependency vulnerability audit, load/soak, deployed alerting, restore or rollback drills. Previous checkpoint results are historical evidence, not fresh passes here.

## Ordered consolidation plan

1. **Close the handoff vertical slice:** executable v1/v2 contract, delivery continuity, replay compatibility, ticket retry and stale-session tests. Exit with producer/consumer plus browser recovery evidence.
2. **Make recovery topology explicit:** shared atomic tickets or enforced single process; reconcile UI state after lost SSE delivery. Keep legacy routing/tools disabled until their separate contracts are qualified.
3. **Finish the first-user journey:** invitation delivery/acceptance and password recovery, with tenant/role/expiry/replay tests. Explicitly separate deferred integrations from launch requirements.
4. **Create one reproducible release candidate:** intentional tracked files, current guidance, CI, pinned product/engine/images and supported configuration. Re-run full local and opt-in distributed gates against that snapshot.
5. **Qualify a controlled pilot:** approved provider destinations, real two-way audio, barge-in, takeover, recording/transcripts, audited CRM writes, provider uncertainty, pacing/soak, alerts and restore/rollback. Only then promote the relevant capability claims.

No implementation milestone should erase the other completion requirements in the existing C01–C15 ledger.

## Independent review synthesis

- Independent architecture lane: governance boundary **CLEAR**, development merge **WATCH**, production **BLOCK**. Its concrete blockers are shared ticket admission and the enabled legacy managed-runtime topology; its general approval of versioned types is not approval of the incompatible published v2 artifacts documented in R02.
- Independent legacy-runtime code lane: **REQUEST CHANGES**, 26 directly reviewed files, four findings (one HIGH, three MEDIUM); incorporated into R05/R08/R09 with the write exposure condition preserved.
- Independent backend/frontend code lane: **REQUEST CHANGES**, 51 reviewed files/snippets (47 in this repository and four sibling engine files), five findings (two HIGH, three MEDIUM), incorporated into R01/R02/R04/R07/R10.

The leader independently checked current source and reproduced fixture/parser incompatibility, malformed legacy XML, ticket-store isolation and test-order failure. Review counts overlap and are not a deduplicated whole-repository count. Historical reviewer findings are not substituted for current evidence. Final synthesis: **REQUEST CHANGES**; production remains **BLOCK**. No claim of full project completion or live certification is made.
