# Source-state consolidation review — 2026-09-07

This is the pre-repair review snapshot. See the later
[transaction/recovery checkpoint](transaction-recovery-closure-2026-09-07.md)
for current fixes, green backend gates and remaining review items. The failures
and counts below are retained as historical evidence, not current test results.

## Assessment

**Final recommendation: REQUEST CHANGES. Independent architecture: BLOCK for production, WATCH for a constrained local/single-process pilot.** This is not approval of the current red test baseline. Ten principal findings follow: four HIGH (with SQLite, multi-worker and legacy-data exposure conditions made explicit) and six MEDIUM, plus lower-priority cleanup debt.

This is a substantial local product candidate, not just a mockup. The product boundary is coherent: the React frontend uses the FastAPI control plane; OpenCall owns canonical provider/media execution; `src/voice_agent` remains a separate compatibility runtime. The most valuable next work is closing transaction, handoff, recovery and release seams, not replacing the frameworks or restoring the deliberately removed in-repo RAG.

Scope: risk-weighted review of current tracked and untracked source, tests, contracts and deployment inputs. The sibling `/mnt/nvme1tb/repos/hermes-call-engine` was inspected read-only at integration boundaries. This is not an every-line audit, dependency vulnerability scan, penetration test or live-media certification. No application fixes, dependency changes, commits or deployments were performed by this review.

Snapshot: branch `vector-rag`, HEAD `2961acb77a092ac504241169e7d461eb23d12352`. Git reports 292 tracked paths changed, 16,586 insertions and 46,186 deletions; much of the deletion is intentional RAG removal. At inventory time there were 277 untracked paths after excluding generated `.omx`, `.omo`, `.sisyphus` and `backend/pytest-of-matheus` trees. These counts describe checkout state, not files all reviewed line by line.

The earlier same-day `current-state-review-2026-09-07.md` predates additional partial implementation. Its missing-v2-route, tool import identity and unwired browser regression findings must not be repeated unchanged. This report records fresh evidence.

## Ranked findings

### S01 — HIGH, SQLite: rejected writes can survive outer rollback

The canonical engine configuration leaves SQLite transaction handling at driver defaults ([session.py:70](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/db/session.py:70)). Inbox insertion uses a nested transaction/savepoint ([call_service.py:377](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:377)); projection can then reject tenant/identity/transport conflicts, and the route calls rollback ([ingest.py:111](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/ingest.py:111)).

**Confirmed:** three current handoff conflict tests return HTTP 409 but leave the inbox row present. A separate test using a fresh observer session confirms that a nested first write survives rollback, while its commit control passes ([atomicity test:15](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_sqlite_transaction_atomicity.py:15)). This is persisted state, not merely the original ORM session cache.

**Impact:** rejected input can occupy an event ID/sequence and interfere with corrected delivery. The established defect applies to SQLite development/test operation; it does not establish a PostgreSQL rollback defect.

**Closure:** explicitly establish correct SQLite outer transaction semantics on all supported Python versions. Keep PostgreSQL behavior unchanged. Pass independent-session rollback/commit tests, rejected-ingest tests and the full backend/browser suites, including concurrency cases.

The observed failure matches SQLAlchemy's documented legacy SQLite savepoint behavior: a savepoint released before an actual outer `BEGIN` does not participate in a later rollback. Its documented transaction-mode options include event hooks compatible with the backend's Python 3.11 support; changing only the Python 3.12+ `autocommit` option would not cover that support range. This is upstream corroboration, not proof of a tested repair. [SQLAlchemy SQLite transaction documentation](https://docs.sqlalchemy.org/en/20/dialects/sqlite.html#enabling-non-legacy-sqlite-transactional-modes-with-the-sqlite3-or-aiosqlite-driver).

### S02 — HIGH: producer handoff markers can strand call projection

OpenCall persists `handoff.requested` and `handoff.fallback.transfer_requested` ([warm marker:1465](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:1465), [fallback marker:1563](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/api/calls.py:1563)). Neither appears in the publishable-event set ([contract:576](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/call_engine_v1.py:576)). The publisher marks unsupported events unmappable without sending them ([publisher.py:38](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/publisher.py:38)). Product projection stops at a missing sequence ([call_service.py:527](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:527)).

**Evidence vs inference:** the producer gate and consumer sequence rule are confirmed in source. A terminal event arriving after a skipped handoff marker can remain stored but unprojected; no live call was placed to demonstrate that operational symptom. The existing fallback serializer labels unknown events `runtime.error`, so publication and fetched/replayed representations also require deliberate compatibility handling ([serializer:295](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/call_engine_v1.py:295)).

**Closure:** align producer publication, consumer, fetch and replay with stable event ID, sequence and envelope identity; add narrowly scoped recovery for already-skipped marker types. Preserve historical envelopes and contiguous-sequence checking. Test creation → warm/fallback handoff → terminal → campaign reconciliation, repeated delivery and replay. The new v2 consumer alone does not close this finding.

### S03 — HIGH for multi-worker deployment: ticket admission is process-local

SSE, handoff and simulation tickets live in dictionaries ([tickets.py:94](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:94), [212](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:212), [288](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:288)). Redis event fanout does not share these dictionaries. A ticket issued on worker A cannot be consumed on worker B; outstanding tickets are lost on restart.

**Closure:** enforce a single-process admission topology for a constrained candidate, or implement shared atomic single-use consumption with TTL, tenant/operator binding and explicit outage behavior. Test issue/consume across workers and restart boundaries. Sticky routing is not restart durability. This is a deployment-conditional blocker, not a claim that the current one-process tests fail.

### S04 — HIGH when legacy CRM is enabled against shared data: tool context does not isolate rows

Legacy customer lookup explicitly uses the service-role client and returns the first phone match without `org_id` ([crm_customer.py:37](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_customer.py:37)). Lookup by ID also has no organization predicate ([78](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_customer.py:78)). Legacy knowledge lookup is similarly unscoped; update/delete filter only by ID ([crm_knowledge.py:56](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_knowledge.py:56), [344](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_knowledge.py:344), [389](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_knowledge.py:389)). The client takes the configured service-role key ([db.py:525](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/utils/db.py:525)).

The wrapper authorizes a tool using context but invokes its handler with user arguments, not a server-derived tenant binding ([server.py:501](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:501), [534](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:534)). Read tools are in the production policy tier; writes are candidate-gated ([policy.py:62](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/policy.py:62)).

**Closure:** keep this compatibility path disabled for shared tenant data, or route it through the governed control-plane gateway with trusted tenant/CRM binding. Add two-tenant read/write/ID/phone tests. Do not interpret tool-name allowlisting as row isolation. No real CRM was accessed in this review. The control-plane CRM gateway is a separate, stronger implementation and is not being described as equally unscoped.

### S05 — MEDIUM: SSE reconnection does not reconcile missed state

Subscriber overflow drops messages ([broker.py:248](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/broker.py:248)). Successful frontend connection only sets `connected`; it does not invalidate/refetch affected caches ([useSSE.ts:264](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useSSE.ts:264)). Call list/detail queries do not poll ([useCalls.ts:56](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useCalls.ts:56)), and window-focus refresh is disabled ([main.tsx:14](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/main.tsx:14)). Handoff queue polling is a separate recovery path and does not cover ordinary call pages.

**Impact:** after a missed terminal/transcript/recording update, an open page can remain stale even when the connection indicator returns to connected.

**Closure:** reconcile tenant-scoped call/detail/artifact/dashboard queries after successful reconnect, or provide cursor-based durable replay. Test disconnect → server-side state change → reconnect with no further events. Existing reconnect tests establish connection ownership, not missed-state recovery.

### S06 — MEDIUM: v2 contract verification is unfinished

The v2 route and typed `call.handoff` payload now exist ([ingest.py:45](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/ingest.py:45), [schemas/ingest.py:355](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/schemas/ingest.py:355)). Current valid/invalid fixtures and consumer flow tests mostly pass. However, the v2 manifest has stale hashes and lacks the expanded artifact inventory, and the command-schema test crashes before validation because it passes unsupported `default_spec` ([test:103](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_call_engine_v2_contract.py:103)). The canonical root gate still checks only the v1 manifest ([verify_p0_p1.sh:41](/mnt/nvme1tb/repos/voice-agent-v5/scripts/verify_p0_p1.sh:41)).

**Confirmed:** targeted suite: 6 failed / 45 passed; four failures concern S01, one is manifest drift, one is the test harness exception. `sha256sum -c` independently reports three v2 hash mismatches. Do not mislabel the harness exception as a proven command-contract incompatibility; that check currently provides no answer.

**Closure:** finish schema/client/handler checks, regenerate and verify the complete v2 manifest, fix the installed-library API usage in the test, and include all contract manifests in the canonical gate. Backend Ruff also flags two import-order errors in the new/updated contract tests. This is an unfinished patch, not grounds to discard the working v2 consumer.

### S07 — MEDIUM: normal ingest reloads complete call history

Every newly inserted event calls `_get_engine_inbox_events`, which loads and sorts the whole stream before skipping previously projected rows ([call_service.py:512](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:512), [598](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/call_service.py:598)). Across N sequential events, cumulative rows loaded grow quadratically.

**Closure:** use the locked projection watermark to fetch the pending suffix during ordinary ingestion; keep full-history loading for explicit replay. Preserve concurrent initial events, gaps and duplicate semantics. Add row/query growth assertions and long-call benchmarks. Complexity is established from source; production latency and capacity were not measured.

### S08 — MEDIUM, legacy-only: generated TwiML is malformed and targets the wrong boundary

The legacy router puts URL-encoded query parameters directly into an XML attribute, leaving raw `&` separators ([twilio_router.py:138](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/twilio_router.py:138)). A fresh standard-library XML parse fails at line 4, column 74 using synthetic values. It targets `/ws/twilio`, while the root runtime defaults to `/media-stream` ([config.py:70](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/config.py:70)). Managed runtime records use `127.0.0.1` ([runtime_manager.py:143](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/runtime_manager.py:143)), not a provider-reachable media endpoint.

**Closure:** leave legacy Twilio routing disabled unless it is explicitly supported. If retained, use proper XML construction/escaping and a validated externally reachable endpoint matching the runtime. Test the generated XML and container/provider topology. Staging currently disables legacy webhooks ([compose:165](/mnt/nvme1tb/repos/voice-agent-v5/infrastructure/staging/docker-compose.yml:165)); this is not an asserted failure of canonical OpenCall calling.

### S09 — MEDIUM for enabled side effects: tool timeout is not cancellation

Synchronous legacy tools run via `asyncio.to_thread` inside `wait_for`, then report ordinary failure on timeout ([server.py:537](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:537), [561](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/server.py:561)).

**Confirmed:** a synthetic in-memory handler returned `Tool timed out` at a 10 ms deadline, then completed its side effect after 80 ms. No provider, file or database was touched. The current regression checks the timeout response but not late completion ([test_tool_policy.py:285](/mnt/nvme1tb/repos/voice-agent-v5/tests/test_tool_policy.py:285)).

**Closure:** use provider deadlines and idempotency/reconciliation for writes/sends, and represent unknown completion explicitly when cancellation is unproven. Add a delayed-side-effect regression. Keeping candidate write tools disabled reduces exposure but does not fix enabled semantics.

### S10 — MEDIUM: claimed handoff UI does not follow cancellation/decline

The page retains its own `claimed` object and renders the media panel from that object ([HandoffsQueue.tsx:229](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/handoffs/HandoffsQueue.tsx:229)). Decline/cancel handlers invoke mutations without clearing the matching claim or stopping media ([376](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/handoffs/HandoffsQueue.tsx:376)); success only invalidates the queue ([useCalls.ts:172](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useCalls.ts:172)). Queue refresh therefore does not necessarily remove the separate claimed-media panel. The SSE hook also lacks subscriptions for the backend's handoff lifecycle event types.

**Impact:** stale media controls can remain after a local or remote decline/cancellation. This is source-backed UI lifecycle debt; a continuing unauthorized live media session was not demonstrated.

**Closure:** clear the matching local claim, invalidate pending media attempts, stop media and clear errors after local terminal mutations; reconcile remote lifecycle events or authoritative status. Add browser tests for cancel/decline/expiry while connected and during pending renewal. The now-passing renewal tests cover a different lifecycle boundary.

### Lower-priority frontend debt

- **LOW:** development mock KPI cards are still labeled `Live` ([Dashboard.tsx:105](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/dashboard/Dashboard.tsx:105)). Use `Sample` or `Mock` when mock mode is enabled. Production mock gating already exists; this is misleading demo labeling, not a production fallback to fake data.
- **LOW:** exported establishment-delete and phone-number CRUD wrappers have no matching backend routes ([establishments.ts:73](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/services/establishments.ts:73), [133](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/services/establishments.ts:133)). No active UI callers were found. Remove unsupported exports or align them to implemented contracts before use; do not present them as currently broken screens.
- The old `ForgotPassword` preview is unrouted. Its optimistic copy is dormant cleanup debt; the active product gap is the explicitly unavailable recovery workflow already listed below. It is not counted as a separate active-flow defect.

## What is good and should be preserved

- **Governance fixes are real:** runtime provisioning now requires a platform superuser and uses server-owned image/environment; drain/resume checks acknowledgment before recording success ([runtimes.py:114](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:114), [275](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:275)). Old findings describing arbitrary tenant image/env are stale.
- **Handoff media fails closed:** fake/missing bridge mode reports unavailable instead of pretending to forward signaling ([calls.py:1110](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/calls.py:1110)). Browser URLs use the control-plane proxy.
- **Durable product design:** campaign reservations commit before engine I/O; enrollment is batched and conflict-aware ([campaign_service.py:167](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/campaign_service.py:167), [671](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/campaign_service.py:671)). Preserve these boundaries while repairing SQLite behavior.
- **Bounded expensive auth work:** password verification runs off-loop with bounded concurrency ([jwt.py:31](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/auth/jwt.py:31)). Tenant-aware query keys, membership constraints and API-key lifecycle have meaningful regression coverage.
- **Recent repairs now have evidence:** canonical tool imports preserve identity; the previously failing ordered policy → CRM pair now passes 22/22. Browser renewal retry, stale-result, forbidden/expired and mismatched-ticket scenarios are wired into the passing browser runner. These establish local behavior, not real media/TURN certification.
- **Frontend delivery is reasonably disciplined:** all 57 tests, typecheck and build pass. Measured build closure: 249,469 initial JavaScript bytes, 801,999 total bytes, 53 chunks, no eager operational page modules. These are build bytes, not transferred bytes or end-user latency.
- **Honest capability boundaries:** unavailable integrations and pending invitations are disclosed. Intentional removal of embedded RAG should remain intact; existing textual knowledge lookup is not proof of an external RAG integration.

## Missing product work versus deferred scope

| Area | Present locally | Still needed |
| --- | --- | --- |
| Auth and tenants | Login, profile, tenant selection, existing-account membership administration | New-user invitation delivery/acceptance, expiry/replay/revocation; password recovery |
| Agents | Config, versions, publish/rollback, simulation surfaces | Selected model/engine qualification and real voice-simulation certification |
| Calls and campaigns | Reservations, projections, artifacts, governed outbound policy, reconciliation | S01/S02 recovery correctness; live media, provider failure, pacing and artifact proof |
| Browser handoff | Claim, ticket renewal, stale-response guards and signaling controls | Cross-worker/restart admission; real microphone/WebRTC/TURN takeover and failure recovery |
| CRM | Governed control-plane bindings, allowlists, audit/idempotency | Real tenant-scoped read/write certification and uncertain-outcome recovery; isolate legacy access |
| Reports and API keys | Operational API/UI flows and local tests | Representative volume, deployed quotas and data verification |
| External RAG, email/calendar, messaging, external MCP | Explicitly deferred/unavailable product surfaces | Choose launch scope; do not count dormant helpers or old mockups as integrated features |

New-user invitation only writes a pending record ([users.py:195](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/users.py:195)); the UI correctly says no email was sent and acceptance is unavailable ([EstablishmentMembers.tsx:125](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/establishments/EstablishmentMembers.tsx:125)). Password reset routes explicitly raise the unavailable capability ([auth.py:157](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/auth.py:157)). These are incomplete user journeys, not hidden successful flows.

## Optimization and maintainability

Prioritize the incremental-ingest fix over frontend micro-optimizations. Preserve batched enrollment, SQL aggregation, bounded password work, capped exports and route splitting. Measure voice end-of-turn → first audio, interruption → output clear, tool latency, projection lag and campaign dispatch lag at p50/p95/p99 under representative concurrency before adding caches or new infrastructure.

After correctness is locked by tests, split the 1,896-line calls router along handoff/media/outbound/artifact boundaries and the 1,602-line campaign service along enrollment/dispatch/lease/reconciliation boundaries. File length is maintenance pressure, not an independent correctness defect. Avoid simultaneous broad refactoring and protocol repair.

Refresh stale guidance: the frontend has a package manifest and TypeScript tooling, migrations exist, Redis fanout exists, and the backend is more than a skeleton. Keep one current capability matrix and closure ledger, with dated evidence rather than contradictory completion reports.

## Release coherence

The local release-input checker passes Python lock freshness and npm direct manifest/lock agreement. It explicitly does not prove a committed release snapshot ([release_inputs.py:1](/mnt/nvme1tb/repos/voice-agent-v5/scripts/release_inputs.py:1)). Both Python locks, the frontend manifest/lock, contracts and actual Alembic revision files remain untracked. The only tracked path in the revisions folder is `.gitkeep`. No `.github` directory/workflow exists in this checkout.

`origin` currently points to `https://github.com/matheusfalcaopinto/triple-hybrid-rag.git`. Resolve the intended destination before publishing; this review did not change it. Do not stage the entire dirty tree blindly, including generated orchestration state.

A release needs intentional tracked inputs, mandatory no-publish CI gates, pinned product/engine/image/config identities, migration evidence and rollback/restore instructions. Passing local tests or building images does not certify Twilio/Meta/Coturn/CRM behavior.

## Fresh verification

| Check | Result |
| --- | --- |
| Root suite | 348 passed, 8 opt-in skips, 15 warnings |
| Ordered tool policy → CRM regression | 22 passed; Supabase credentials cleared |
| Tool schema validator | No schema issues; no live tools executed |
| Frontend | 57 passed, no skips; TypeScript and production build passed, Chromium 139 |
| Root static | Ruff passed; mypy passed for 52 source files |
| Backend static | mypy passed for 101 source files; Ruff failed on two contract-test import blocks |
| Targeted v2 + SQLite suite | 6 failed, 45 passed; see S01/S06 |
| Full backend suite | 6 failed, 624 passed, 41 opt-in skips, 2 warnings in 316.10 seconds on the final repeat run; same six failures as targeted suite |
| Release inputs | Python locks current; npm direct specifications agree |
| v1 manifest / whitespace | Passed |
| v2 manifest | Failed: three stale hashes; complete artifact coverage test fails |
| Isolated legacy diagnostics | Malformed XML and late side effect after timeout confirmed |

Not run for this review: opt-in PostgreSQL/Redis/product-engine/proxy suites, sibling engine full suite, new image builds, real Twilio/Meta/Coturn/CRM calls, penetration testing, dependency vulnerability audit, load/soak, deployed alerts, restore or rollback drills. Historical passes are not reported as fresh results.

Final read-only freshness pass on 2026-09-07 repeated the canonical `root`, `backend`, `frontend`, `static` and `release-inputs` gates plus the ordered tool-policy/CRM regression and v2 checksum check. Root Python tests ran with `SUPABASE_URL='' SERVICE_ROLE_KEY='' SUPABASE_USE_STUB=false`; backend tests used their isolated SQLite fixture, and browser tests used provisioned Chromium 139 and isolated APIs. Results agree with the matrix above. The independent code, frontend and architecture reviewers rechecked their findings against current source and retained their recommendations. The final inventory has 278 non-generated untracked paths, including this report, compared with 277 before the report was created. All 55 local evidence links resolve to existing files and valid line numbers.

## Closure order and exit criteria

1. **Restore a green, trustworthy baseline:** S01 transaction repair, finish S06 contract verification and lint. Exit with full backend/root/frontend gates and targeted independent-session rollback evidence.
2. **Close the handoff end to end:** producer/consumer sequence continuity, historical compatibility, retries, terminal projection and campaign reconciliation. Exit with actual local producer-to-consumer tests plus real-media certification separately.
3. **Close recovery and exposure boundaries:** explicit ticket topology, missed-SSE-state reconciliation, disabled or qualified legacy routes/tools. Exit with disconnect/restart/cross-worker and two-tenant tests appropriate to supported scope.
4. **Finish the first-user journey:** invitation delivery/acceptance and recovery, or explicitly restrict the candidate to administratively provisioned accounts. Exit with abuse, expiry, replay, revocation and browser tests.
5. **Freeze and qualify one release candidate:** intentional Git inputs, correct destination, CI, pinned engine/images/config, migration/restore/rollback evidence, then approved live provider/media/CRM and soak checks. Promote only capabilities whose evidence is complete.

The existing full-project completion ledger remains broader than this review. Closing one batch must not erase onboarding, live qualification or release requirements.

## Independent synthesis

- Independent code/spec/security reviewer: **REQUEST CHANGES**, 30 reviewed files/specs/tests including guidance, with two HIGH, one MEDIUM and one LOW finding. Independently reproduced SQLite rejection/rollback, v2 manifest/test-helper and import-order failures. Incorporated into S01/S04/S06; low import formatting is grouped with S06 verification debt.
- Independent frontend code reviewer: **REQUEST CHANGES** for production/closure, 39 reviewed files, with three MEDIUM and two LOW findings. Incorporated into S05/S10 and lower-priority debt. Its conditional unrouted password-preview concern is classified here as dormant cleanup plus the real missing account-recovery journey, not a third active frontend bug.
- Independent architect: **BLOCK** for production, **WATCH** for a constrained local/single-process pilot. Reviewed 12 primary repository files and three sibling engine contract/test files. Confirmed producer/consumer handoff asymmetry and process-local ticket admission; recognized stronger platform governance, repeated SSE authorization and conservative replay behavior. Incorporated into S02/S03 and the release boundaries above.

Reviewer file counts overlap and include guidance; they are not a deduplicated every-line audit count. The review lanes were launched separately with clean contexts and explicit read-only scopes. The leader's full test results are recorded above; unavailable reviewer Python-LSP diagnostics are not represented as passing diagnostics.

**Strongest counterargument:** this is intentionally conservative candidate software: capabilities are labeled honestly, Redis fanout exists, replay refuses silent drift, and a tightly constrained pilot can use a single process. Those are strengths. They do not repair the current rollback failures, missing handoff publication or account/release gaps, and sticky routing does not establish restart durability.

The skill's deterministic synthesis is therefore **REQUEST CHANGES**: both code reviewers request changes and the architect blocks production. No claim of full-project completion or live certification is made. Only this review artifact was created/updated; application source was not changed.
