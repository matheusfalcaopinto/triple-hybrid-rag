# Repository closeout review — 2026-09-07

## Assessment and scope

**Recommendation: REQUEST CHANGES for whole-project closeout.** The repository is a substantial, locally testable product candidate, not merely a backend skeleton and frontend mockup. The highest-value work is completing integration, isolation, recovery and release boundaries. A framework rewrite or restoration of the deliberately removed embedded RAG is not justified by this review.

Subsequent continuations: [R06 replay consistency](replay-consistency-closure-2026-09-07.md) and [R07 canonical CRM write uncertainty](crm-write-uncertainty-closure-2026-09-07.md) are now locally repaired and independently approved. R07 also includes an actual-PostgreSQL reproduction and forward-only correction of the CRM destination conflict-index mismatch; no live migration was applied. The root/master/frontend entry guides were refreshed. The findings and test counts below describe the original review snapshot; R06 and R07 are no longer unfixed findings in the repaired source. The remaining findings and whole-project REQUEST CHANGES verdict still stand.

2026-09-08 continuation: [R02 standalone CRM containment](root-crm-isolation-2026-09-08.md)
and [R05A session timeout/retry containment](root-tool-timeout-2026-09-08.md) now
have their own dated local evidence. The original unscoped standalone CRM paths
and ordinary retry-shaped timeout findings below are historical, not descriptions
of the repaired snapshot. R02 ends with bounded COMMENT/CLEAR; frozen R05A R6
ends with code APPROVE/zero issues and architecture CLEAR. Authenticated managed
CRM delivery and full R05B durable reservation, destination idempotency/readback
and restart recovery remain open. These local closures do not change the
whole-project REQUEST CHANGES verdict or certify live services and release.

2026-09-08 C09A continuation: [script annotation cleanup](script-annotations-2026-09-08.md)
is locally APPROVE/CLEAR after independent review. Seven typing diagnostics were
removed without executable source changes; the wider type check still fails
with27 errors. Final root853 and backend1075 ordinary tests pass with opt-in
integration skips disclosed. This does not close CLI/tool behavior, integration,
live certification or release requirements, nor alter the whole-project verdict.

2026-09-11 C09B continuation: [manual CLI execution repair](cli-tool-boundary-2026-09-08.md)
now has independent code APPROVE and architecture CLEAR on a hash-pinned snapshot,
with one nonblocking LOW annotation follow-up. Callback/session dispatch, full
chat tool history, owned SDK cleanup, strict input/identity handling and honest
tester exits are repaired; actual entrypoint and failure-path regressions pass.
Fresh guarded root973/backend1075 tests pass with opt-in skips disclosed, plus
201 focused checks and canonical/targeted static gates. Wider typing debt is
14 diagnostics, not zero. This bounded repair does not change the whole-project
REQUEST CHANGES verdict or close harness, live integration and release gaps.

2026-09-11 C09C planning follow-up: [verification-boundary diagnostics](verification-boundary-review-2026-09-11.md)
reproduce false-positive validator outcomes, client/catalog lifecycle faults,
actual SDK cancellation masking, a harness generated-adapter mismatch and
operational-script input/credential-diagnostic defects. Twelve passing diagnostic
observations confirm existing defects, not repairs. Wider typing remains14errors;
all prior approved source snapshots remain intact. The next Responses-validator
repair has a dedicated PRD/test-spec; independent planning reviews and execution
status are recorded separately. Whole-project REQUEST CHANGES remains unchanged.

This is a risk-weighted review of the current dirty working tree, including untracked implementation, contracts, tests and deployment inputs. The sibling OpenCall checkout was inspected read-only at the integration boundary. This is not an every-line audit, dependency-vulnerability scan, penetration test, accessibility certification or live-media certification. No application/test source, dependencies, migrations, Git remote or external service was changed by this review.

Snapshot: branch `vector-rag`, HEAD `2961acb77a092ac504241169e7d461eb23d12352`; 292 tracked paths changed, 16,786 insertions and 46,195 deletions. There were 281 non-generated untracked paths before this report, excluding `.omx`, `.omo`, `.sisyphus` and `backend/pytest-of-matheus`. These are inventory counts, not a claim that every path was audited. Much of the deletion is intentional RAG removal. HEAD alone does not identify the tested source.

The earlier [source-state review](source-state-review-2026-09-07.md) is a historical pre-repair snapshot. Its S01/S05/S06/S07/S10 findings must not be presented as still unfixed without new evidence. The transaction/recovery and incremental-ingest changes now pass the fresh local gates below.

## Current findings

Seven consolidated findings: two HIGH and five MEDIUM. Several are explicitly conditional on enabled legacy paths or multi-worker deployment; these conditions are part of the findings, not evidence of failure in the default constrained candidate.

### R01 — HIGH: producer handoff events can leave a permanent projection gap

Evidence: the actual engine persists [`handoff.requested`](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:1465) and [`handoff.fallback.transfer_requested`](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:1563). Those types are absent from its [publishable set](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/call_engine_v1.py:576). The [publisher marks them unmappable without HTTP](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/publisher.py:38), and the [dispatcher excludes unmappable rows](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/dispatcher.py:17). The product correctly [stops projection at a missing sequence](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:545).

Consequence inferred from these confirmed code paths: a later terminal/artifact event can remain stored but unprojected, leaving product/campaign state behind the engine. The v2 consumer and green schema fixtures do not establish producer compatibility. No live call was used to demonstrate this symptom in this review.

Related continuity hazards belong in the same repair: the engine's [fallback serializer maps unknown events to `runtime.error`](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/call_engine_v1.py:295), and its [handoff metadata reader prefers nested user metadata](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:657), losing outer handoff IDs/expiry on the raw warm-event shape. Preserve event identity and previously observed envelopes when repairing publication; do not simply reinterpret historical event IDs.

Closure: one producer → publish → consumer → retry → fetch → replay contract, with stable envelope identity and narrowly scoped recovery of already-skipped markers. Test creation, warm handoff, fallback, terminal state and campaign reconciliation against both actual local applications. Keep the separate producer-continuity plan's unresolved design/review gate visible.

### R02 — HIGH when legacy CRM accesses shared data: tenant context does not isolate rows

The legacy [customer lookup explicitly returns the first service-role phone match without organization scope](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_customer.py:38); [ID lookup is also unscoped](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_customer.py:78). [Knowledge lookup](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_knowledge.py:56) and enabled update/delete handlers have the same boundary. [Customer creation selects the first organization](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_customer.py:137).

The dispatcher uses tenant/agent context for tool authorization, rate limiting and audit, then [calls the handler with only its supplied arguments](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:534). These [CRM reads are production-tier tools](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/policy.py:62). [Automatic prefetch](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/context.py:140) can put the resulting foreign customer into a call prompt before an explicit model tool request.

Independent synthetic proof used the actual dispatcher/handlers with two organizations and explicit org-A context: reads returned org-B's customer, knowledge search returned both organizations, and prefetch chose B. Default production policy denied candidate writes; explicit allowlisting allowed a foreign customer update, foreign knowledge deletion and first-organization insertion. No real CRM was accessed. Severity is conditional on enabling this compatibility path against shared data; it is not a finding that the canonical gateway is equally unscoped.

The canonical [tool gateway derives the binding from the persisted call tenant](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/tool_gateway.py:374), and its [adapter applies organization predicates](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/crm_adapter.py:91). Three independent focused gateway regressions passed in this review.

Closure: keep shared-data legacy use disabled, or route it through the governed gateway / require trusted row scope in every handler and prefetch. Test two tenants sharing a phone, foreign IDs, reads, enabled writes, creation and final prompt contents. An allowlist is not row-level isolation.

### R03 — MEDIUM, deployment-conditional: tickets are process-local

The [SSE ticket store](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:94), handoff ticket store and simulation ticket store keep independent in-memory dictionaries. Redis event fanout does not share those dictionaries. A fresh two-store probe confirmed a ticket issued by A is rejected by B and remains consumable by A.

A ticket routed to another worker therefore fails admission; outstanding tickets also disappear on restart. This is a deployment-conditional defect, not failure of the supported single-process tests. Sticky routing does not provide restart durability.

Closure: enforce and qualify a single-process candidate topology, or implement shared atomic single-use tickets with expiry, tenant/operator binding and explicit outage behavior. Prove cross-worker issue/consume, replay rejection, restart and revocation before advertising HA. Treat durable event delivery separately: [post-commit callbacks are best-effort](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/db/session.py:49), Redis uses transient publish, and [slow-subscriber queues drop events](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/broker.py:248).

### R04 — MEDIUM, legacy-only: backend TwiML cannot admit a call into the root runtime

The backend [inserts a query-bearing URL directly into XML](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/twilio_router.py:138). A fresh standard-library parse of synthetic output failed with `not well-formed (invalid token): line 4, column 78`. The URL targets `ws://127.0.0.1:PORT/ws/twilio`, while the root route defaults to `/media-stream`. The [governed runtime address is explicitly a loopback management address](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/runtime_manager.py:47), not a provider-public media endpoint.

Escaping XML alone is insufficient. Root [requires a registered, one-time media token](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:738); backend-generated parameters do not register that admission. Its existing signed incoming/outbound webhooks create the token. Official Twilio documentation also requires WSS and disallows Stream URL query strings; custom values belong in nested Parameters. [Twilio Stream reference](https://www.twilio.com/docs/voice/twiml/stream).

Closure: explicitly retire/contain this unsupported legacy path, or define separate platform-owned public ingress and authenticated admission that reaches the actual configured runtime route. Keep private management URLs private; do not weaken the media token requirement. Test generated XML, signed admission, token binding/reuse and reverse-proxy topology end to end. Legacy Twilio remains disabled by default; this does not assert that canonical OpenCall calling has this same defect.

### R05 — MEDIUM when synchronous side-effect tools are enabled: timeout is not cancellation

The legacy async dispatcher [wraps `asyncio.to_thread` in `wait_for`](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:537) and [returns ordinary failure on timeout](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:561). A fresh in-memory handler returned `Tool timed out` after a 10 ms deadline, then completed its synthetic side effect after 80 ms. The response does not prove that a send/write did not happen.

Closure: provider-side deadlines, destination idempotency and reconciliation for side effects; represent unknown completion explicitly where cancellation cannot be proven. Add delayed-side-effect and retry tests. Default candidate-tool restrictions reduce exposure but do not repair enabled execution semantics.

### R06 — MEDIUM: explicit replay can overwrite newer projection state

The recovery [replay endpoint](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/ingest.py:130) invokes a service that [snapshots the full inbox first](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:570), then [acquires the call lock](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:593) and resets/rebuilds its projection from that earlier snapshot. Ordinary ingest's recent locking fix does not cover this separate path.

Source-confirmed ordering, inferred concurrency outcome: replay reads events 1–2; ingest commits terminal event 3 while replay waits; replay then locks the refreshed call, resets it and applies only 1–2. The call can regress while event 3 and some newer artifacts remain stored. This interleaving was independently reviewed, not reproduced against PostgreSQL during this turn.

Closure: acquire and refresh the call lock before the authoritative replay-history read, preserving immutable identity validation. Add a PostgreSQL replay-versus-ingest regression that blocks on the lock, commits the newer event and proves final projection/artifact consistency.

### R07 — MEDIUM: canonical CRM writes also need explicit timeout uncertainty

The canonical gateway correctly reserves its audit before external I/O and returns uncertainty if final audit persistence fails. However, [handler timeout is an ordinary `tool_timeout` failure](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/tool_gateway.py:184), and [adapter request failures](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/crm_adapter.py:331), including response timeouts, become `crm_request_failed`. The adapter [always receives the read timeout](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/crm_adapter.py:346), even for writes, despite a separate outer write timeout.

The source establishes the classification/configuration mismatch. Remote commit followed by a lost/timed-out response is a possible failure scenario, not a live CRM incident observed here. Existing same-invocation audit deduplication is valuable and must be preserved; it does not justify telling a caller that an externally dispatched write definitely failed or blindly retrying with a new invocation.

Closure: distinguish definite pre-dispatch failure from unknown post-dispatch completion; use method-appropriate deadlines and destination idempotency/readback where available. Add delayed-response write tests covering audit state, caller-visible uncertainty and safe retry/reconciliation. Treat this as a canonical-path requirement distinct from the legacy thread-cancellation proof in R05.

## Frontend follow-ups, not equivalent to the release blockers above

- **MEDIUM defense-in-depth:** the [handoff URL builder](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/services/calls.ts:335) and [simulation URL builder](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/services/simulations.ts:83) accept foreign absolute URLs and append tickets without an origin/path allowlist. Current backend responses use the intended control-plane proxy, so this is not evidence of an active credential leak. Pin to the configured API origin and expected proxy route/schemes; test foreign origins, malformed schemes and runtime-direct URLs. Do not assume API origin must equal browser-page origin.
- **LOW deployment/privacy choice:** [Google Fonts](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/index.html:8) and an [Unsplash login background](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/auth/auth.css:34) make third-party requests. Decide whether the supported deployment should self-host them; these are availability/privacy dependencies, not a demonstrated password leak.
- **LOW efficiency:** [CallsActive callbacks refetch](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/calls/CallsActive.tsx:23) while [useSSE also invalidates call queries](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useSSE.ts:269). Give refresh ownership to one layer and verify request counts. React Query may deduplicate/cancel work; this review did not measure duplicated network traffic.
- **LOW cleanup:** dormant feature-preview/help/billing scaffolding remains. Active unavailable-route gating is honest; remove unused scaffolding only after checking callers, rather than treating intentionally unavailable features as misleading working screens.

## Release and product gaps, distinct from code defects

| Area | Current state | Closeout requirement |
| --- | --- | --- |
| Reproducible release | Only `.gitkeep` is tracked among migration revisions; contracts, Python locks and frontend manifests/lock are untracked. Dockerfiles already consume those locks. | Deliberately capture the intended source/migrations/contracts/locks, pin the companion engine and build inputs, then verify a clean checkout. Do not stage all dirty/generated/private files blindly. |
| Git destination and CI | `origin` currently points to `matheusfalcaopinto/triple-hybrid-rag`; no checked-in GitHub/GitLab/Jenkins pipeline was found. | Resolve the intended destination before publishing; make root/backend/frontend/engine, migrations, contracts and image gates mandatory. No remote was changed. |
| New-user onboarding | [Existing accounts can be added; new invitations are only persisted as pending](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/users.py:195). | Delivery, acceptance, expiry, replay, revocation and deduplication, or an explicitly admin-provisioned launch. Pending is honest but is not completed onboarding. |
| Account recovery | [Forgot/reset-password return unavailable](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/auth.py:157). | Token/email recovery, verification and abuse controls if this is in the supported launch. Do not promise self-service recovery today. |
| Real voice/media/CRM | Candidate implementations and local tests exist. | Dated Twilio/Meta approval and call evidence, real browser/Coturn handoff and simulator, scoped CRM read/write evidence, retries/artifacts and rollback. |
| Operations | Local readiness/config checks exist. | Representative migration upgrade, backup/restore and rollback evidence, target-concurrency soak, latency/error SLOs, alerts and deployed failure drills. |
| Deliberately unavailable product scope | External RAG/ingestion, external MCP/SDK, email/calendar/messaging, billing and broader HA are not completed launch features. | Keep explicit in the product contract/backlog; do not recreate deleted embedded RAG or silently expand the closeout definition. |

The [full C01–C15 ledger](/mnt/nvme1tb/repos/voice-agent-v5/.omx/plans/finish-project-20260905.md), [readiness matrix](p1-readiness-matrix.md) and [remaining backlog](/mnt/nvme1tb/repos/voice-agent-v5/docs/remaining-backlog.md) remain broader than any one repair. Local green tests do not erase these requirements.

## What is good and should be preserved

- **Real security improvements:** [platform-only runtime provisioning](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:114), server-owned image/environment and persisted-row guards. [Drain/resume require acknowledgment](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:275) before recording success. The old arbitrary tenant image/env finding is stale.
- **Durable business boundaries:** [campaign reservations commit before engine I/O](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/campaign_service.py:651); stable identities, conservative uncertainty handling, tenant checks and gateway auditing/idempotency are meaningful foundations. These are not blanket exactly-once guarantees.
- **Actual executable contract work:** v2 routes/typed handoff consumption, client/schema tests, full manifests, immutable raw-event conflict checks and explicit replay exist. Consumer correctness must still be paired with producer continuity.
- **Transaction repairs are tested:** canonical [SQLite BEGIN handling](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/db/session.py:93), independent rollback regressions and current PostgreSQL-aware locking are present. The fresh backend gate passes.
- **Frontend is an application now:** operational routes, tenant-aware query identity, stale-auth protection, real API smoke and lifecycle tests. [Reconnect reconciliation](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useSSE.ts:177) and handoff terminal/unmount cleanup supersede the old S05/S10 findings.
- **Honest boundaries:** [unavailable routes](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/App.tsx:119), development-only mock gating and [knowledge-provider messaging](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/agents/AgentKnowledge.tsx:18). The [capability registry](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/capabilities.py:23) does not promote local work to production.

## Optimization and maintainability

Already improved, with evidence:

- Normal ingest [reads the identity anchor plus pending suffix in pages of 100](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:515). Freshly passing SQL-result-count regressions bound 32/96 ordered projectable-event streams at 64/192 returned rows, versus the historical 528/4,656. This removes quadratic returned-row work on that path; it is not a measured production-latency result. Full replay and terminal no-op tails have separate limits.
- [Campaign enrollment batches inserts and handles conflicts](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/campaign_service.py:167), rather than doing one insert/query per lead.
- [Password verification is off-loop and concurrency-bounded](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/auth/jwt.py:31).
- Operational screens are lazy-loaded. The fresh browser build measured 249,470 initial JavaScript bytes, 804,827 total JavaScript bytes and 53 chunks, with no eager operational-page modules. These are static build bytes, not transfer size or user-perceived latency.

Next optimization work should be measured: long-call/backlog transaction duration, explicit replay memory/concurrency, representative report query plans, SSE loss/reconciliation under bursts, and actual voice turn/barge-in p95/p99 at a declared call concurrency. Do not optimize SQL, media or React based only on unit-test runtime.

Maintainability debt is concentrated: `calls.py` is 1,900 lines; `campaign_service.py` 1,602; legacy `app.py` 1,358; calendar tools 1,716; WhatsApp tools 1,437. File size alone is not a bug. After correctness is locked with tests, extract cohesive command/reservation, handoff and projection responsibilities while preserving transaction ownership; avoid a broad abstraction rewrite. Remove unused unsupported wrappers/dormant previews after checking callers, not the active frontend or the user-owned backup.

Documentation also needs one current entry point: the [master guide still says npm commands are documentation-only](/mnt/nvme1tb/repos/voice-agent-v5/docs/project_master_guide.md:59), which contradicts the working local manifest/tooling. Distinguish “exists locally” from “tracked in Git”: the latter gap is still real. Installed tests emit Pipecat/FastAPI and Ruff configuration deprecations; schedule a separately tested compatibility pass, not an incidental dependency upgrade.

## Verification performed in this review

| Gate | Fresh result |
| --- | --- |
| Root pytest | 348 passed, 8 opt-in skips, 15 warnings |
| Backend pytest | 637 passed, 47 opt-in skips, 2 warnings; 59.67 seconds |
| Frontend | 61 passed, 0 skipped; 73.28 seconds; TypeScript and production build passed |
| Root/backend static | Ruff passed; mypy passed for 52/101 source files |
| Contracts/tools | v1/v2 checksums, tool schema validator and `git diff --check` passed |
| Release inputs | Python locks current; npm direct manifest/lock specifications agree |
| Isolated diagnostic probes | Malformed legacy XML; cross-instance ticket rejection; late sync-tool side effect; independent two-organization legacy CRM proof |
| Independent targeted backend run | 190 passed in 14.57 seconds across runtime provisioning, v2 contract, readiness/signaling boundaries and internal tools; overlaps the full backend suite |

Commands used `scripts/verify_p0_p1.sh` targets `root`, `backend`, `frontend`, `static`, `release-inputs`, plus bounded synthetic diagnostics. Supabase credential variables were cleared and no live tool was executed. Frontend used installed Playwright via `PLAYWRIGHT_MODULE_PATH=/usr/local/lib/node_modules/playwright` and Chrome 152.0.7977.82 via `CHROME_EXECUTABLE_PATH=/usr/bin/google-chrome`.

The first backend run ended with 550 passes, 1 failure and 88 errors after SQLite reported `database or disk is full`. The first browser run also encountered explicit Vite `/tmp` ENOSPC, a pending API request timeout and browser termination; the owned suite was stopped. `df` initially showed zero available bytes on `/`, with approximately 26 GB available on the NVMe volume. Moving only `TMPDIR` to a new NVMe temporary directory produced the full green reruns above. This is environment recovery, not a source fix or proof of the original browser timeout's exact cause. The final capacity check showed 2.4 GB available on `/`, still rounded to 100% used; this review did not establish a durable capacity fix or clean unrelated files/services. All review-owned test processes had exited before handoff.

Not freshly run: Docker PostgreSQL/Redis/product-engine/proxy integrations, image builds, the sibling engine full suite, live providers/CRM, load/soak, restore or rollback. The [preceding incremental-ingest checkpoint](incremental-ingest-closure-2026-09-07.md) contains dated successful local integration runs; they are historical evidence, not reruns in this review. No complete `all` gate or live production certification is claimed.

## Recommended closeout order

1. **Close correctness and isolation gaps:** end-to-end handoff continuity, replay locking and supported CRM isolation/uncertainty. Include immutable history, skipped-marker recovery and actual producer/consumer/retry/replay/campaign-terminal tests. Keep shared-data legacy CRM disabled until scoped.
2. **Make supported deployment and legacy boundaries explicit.** Enforce one-process admission or prove shared tickets. Contain/retire legacy Twilio, or qualify its public admission. State exactly which runtime/tool paths are supported.
3. **Complete the first-user journey** within the chosen launch contract: provisioning/invitations, acceptance and recovery, with abuse/expiry/replay/browser coverage.
4. **Capture one reproducible release candidate** across product and engine: intentional tracked files, correct Git destination, CI, locks/images/config, migration preflight and rollback/restore tests.
5. **Qualify that exact candidate live**, then run concurrency/soak and operational drills. Promote individual capabilities only when their evidence is complete.

Do not start with cosmetic refactoring or another feature expansion. The project already has enough implemented surface to justify finishing these seams first.

## Independent synthesis

- **Code/spec/security reviewer — REQUEST CHANGES.** Directly inspected 51 source/test/spec/doc/instruction files or excerpts, plus Git inventory and manifests; independently ran 190 targeted backend tests. Confirmed current handoff, legacy CRM, replay-ordering, process-local ticket and canonical CRM timeout issues. Earlier runtime injection, drain/resume acknowledgment, v2 consumer and frontend recovery findings were not recycled as unfixed defects.
- **Architecture reviewer — BLOCK for advertised handoff and whole-project production closure; WATCH for a constrained single-process pilot.** Independently rechecked the actual sibling producer/publication chain, product gap handling and replay lock ordering. An initial broader “source-complete” interpretation was corrected after checking these seams. The pilot qualification is not clearance to use the broken handoff path or shared-data legacy CRM. No exhaustive architecture file count was supplied, so none is claimed.
- **Frontend reviewer — COMMENT for the inspected active frontend slice.** Inventoried 88 source files and 21 tests and directly reviewed route/layout/auth/API/SSE/WebRTC and operational/preview paths; the inventory is not a claim of line-by-line coverage. Independent TypeScript/build checks passed. No new HIGH/CRITICAL finding in that slice; URL pinning, external assets, duplicate refresh ownership and dormant scaffolding remain bounded follow-ups.

The strongest argument for approval is the now-substantial implementation, honest capability gates and 1,046 passing root/backend/frontend tests. It supports continued candidate development, not production closure: current tests do not cover the confirmed producer gap, replay concurrency, cross-worker admission or all uncertain side effects. LSP/code-intelligence transport was unavailable in reviewer lanes; direct Ruff, mypy and TypeScript results are the static evidence, not an invented clean LSP report.

**Final recommendation: REQUEST CHANGES.** Preserve the working foundations, finish the identified integration/isolation/recovery boundaries, capture a reproducible source candidate, then qualify that exact candidate against live systems. This review created only this report as its intentional deliverable; no application or test implementation was edited and no production capability was promoted.
