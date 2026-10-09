# Repository consolidation review — 2026-09-07

## Verdict and scope

**REQUEST CHANGES for release.** This is a substantial, locally integrated product candidate, not merely the old backend skeleton or frontend mockup. The immediate need is boundary correctness, operational UI consistency, and reproducible release qualification—not a broad rewrite.

Reviewed the current working tree on `vector-rag`, based on HEAD `2961acb77a092ac504241169e7d461eb23d12352`. The tracked diff contains 291 changed files: 197 modified and 94 deleted, with 16,167 insertions and 46,089 deletions. These figures exclude untracked files and are **not** the count of files line-audited.

Method: independent code-reviewer and architect lanes, a focused frontend/API inventory, parent source tracing, and fresh local verification. This is a repository-wide consolidation review with risk-focused inspection, not an exhaustive security certification or every-line audit. Application source was not modified.

Independent code-reviewer lane: 38 directly read files, plus repository searches/AST checks; recommendation REQUEST CHANGES. The architect returned WATCH for a constrained local pilot and BLOCK for production. Frontend and parent inspection overlap those files, so counts are not added together or confused with the 291-file diff.

Architecture assessment: **WATCH** for an explicitly constrained single-process local/fake pilot; **BLOCK** for production qualification. Single-process constraints can be an intentional release scope; this review does not require an unsolicited HA rewrite.

## Fresh verification

| Gate | Result on this checkout | Boundary |
| --- | --- | --- |
| Root | 343 passed, 8 skipped; v1 manifest and diff whitespace checks passed | Local tests; no live provider calls |
| Backend | 453 passed, 44 failed, 39 skipped in 279.48 seconds | All 44 failures are in runtime-provisioning acceptance tests |
| Frontend | 54 passed; TypeScript check and production build passed | Includes production-bundle browser smoke against isolated real backend APIs |
| Python static analysis | Ruff passed in root/backend; Mypy passed for 52 root and 101 backend source files | Does not prove behavior |
| Release input preflight | Python locks current; npm direct manifest specifications agree | Explicitly does not prove Git tracking or a committed release snapshot |

Backend skips comprise 29 PostgreSQL-gated and 10 Redis-gated cases. Docker integration, release images, the full sibling OpenCall suite, and staging/live provider/media/CRM tests were **not rerun in this review**. Earlier documents' integration results are historical, not fresh certification.

The first frontend attempt had 10 browser failures because the review's temporary directory made Chromium's Unix socket path too long. Rerunning unchanged source with a shorter temporary path passed all 54 tests. This was a test-environment issue, not a product defect. Successful browser runtime: Chromium 139.0.7249.0.

The root tool validator reported no schema issues but an empty execution-results list: this is not evidence of successful real tool invocation.

Reproduction commands:

```bash
bash scripts/verify_p0_p1.sh root
cd backend && PYTHONPATH=src .venv/bin/python -m pytest -q --tb=line --show-capture=no
bash scripts/verify_p0_p1.sh frontend
bash scripts/verify_p0_p1.sh static
bash scripts/verify_p0_p1.sh release-inputs
```

Run each from its appropriate directory; the root script expects the repository's existing Python environments. The frontend review supplied the installed Playwright/Chromium paths and a short NVMe temporary directory.

## Ranked actionable findings

### F01 — P1 / High: tenant-controlled runtime provisioning crosses the platform boundary

**Evidence:** Tenant administrators can submit a Docker image and arbitrary environment through [backend/src/control_plane/api/routers/runtimes.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:100). The manager passes that image to Docker and merges caller environment after injecting the establishment identity and service bearer token: [backend/src/control_plane/services/runtime_manager.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/runtime_manager.py:59). Caller values can therefore replace reserved identity/control settings. Caller environment is also persisted in `env_config` at [backend/src/control_plane/api/routers/runtimes.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:142).

**Impact:** A tenant-admin operation can select platform-executed code and alter runtime trust settings when Docker provisioning is enabled and reachable. This establishes an authorization/configuration boundary failure; it does **not** establish container escape or confirmed host compromise.

**Repair:** Make provisioning a platform-only operation with a server-owned approved image/configuration profile; reject public overrides and case-insensitive reserved keys. Validate an establishment before Docker I/O. Apply the policy to existing stored runtimes before start/restart/control/polling, preserving stop for containment. Do not silently sanitize and bless legacy rows.

**Acceptance:** The existing [backend/tests/test_runtime_provisioning.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_runtime_provisioning.py:79) suite must pass, including legitimate platform creation, tenant rejection, forbidden overrides, nonexistent tenants, old-row quarantine, and worker behavior. Its 44 failures are parameterized cases in an unfinished hardening change, not 44 separate vulnerabilities.

### F02 — P1 / High: drain/resume can report success after runtime failure

**Evidence:** [backend/src/control_plane/services/runtime_manager.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/runtime_manager.py:217) returns `success: false` on non-200 responses or network errors. The routes discard this result and unconditionally persist `draining` or `running`: [backend/src/control_plane/api/routers/runtimes.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:259) and [backend/src/control_plane/api/routers/runtimes.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/runtimes.py:288).

**Impact:** Operators can believe admission is stopped or resumed when the command was rejected or never delivered.

**Repair/acceptance:** Require an acknowledged successful result before changing state; return a truthful upstream-unavailable/failure response otherwise. Test 403, network timeout, malformed results, successful transitions, and unchanged persisted state on failure.

**Bounded reproduction:** The independent reviewer substituted a manager returning `success: false`; drain returned `draining` and flushed, and resume returned `running` and flushed. No runtime or provider was contacted.

### F03 — P2 / Medium: the handoff queue is not a live operational queue

**Evidence:** [frontend/frontend-mookup/src/api/hooks/useCalls.ts](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useCalls.ts:105) performs an ordinary query without polling; [frontend/frontend-mookup/src/pages/handoffs/HandoffsQueue.tsx](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/handoffs/HandoffsQueue.tsx:17) has no SSE subscription; [frontend/frontend-mookup/src/main.tsx](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/main.tsx:12) disables focus refetch. No global layout subscription fills this gap. Local mutations invalidate the query, but remote arrivals do not.

**Impact/inference:** An operator who leaves an empty queue open can miss a subsequently created, expiring handoff.

**Repair/acceptance:** Subscribe to tenant-scoped handoff changes, with bounded polling/reconnect resynchronization where needed. Test another session creating, claiming, and expiring handoffs while this page remains open.

### F04 — P2 / Medium: campaign pause/resume leaves the list stale

**Evidence:** [frontend/frontend-mookup/src/api/hooks/useCampaigns.ts](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useCampaigns.ts:114) and the resume hook invalidate only the detail key, although the list page exposes those actions. Start/cancel already invalidate both list and detail.

**Impact:** A successful pause can leave a “running” card and Pause action on screen; resume can leave the inverse.

**Repair/acceptance:** Invalidate or update the relevant tenant list and detail/stat queries. Test the action from the list, not only from the detail page.

### F05 — P2 / Medium: missing establishment metrics are presented as measured zeros

**Evidence:** [frontend/frontend-mookup/src/pages/establishments/EstablishmentDetails.tsx](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/establishments/EstablishmentDetails.tsx:75) labels zero agent/member counts and a fallback `$0.00` as backend data. The actual [backend/src/control_plane/schemas/establishment.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/schemas/establishment.py:59) contains none of those metrics. Establishment creation already inserts its creator membership at [backend/src/control_plane/api/routers/establishments.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/establishments.py:94).

**Impact:** The page reports incorrect operational facts, including zero members for a tenant known to have its creator.

**Repair/acceptance:** Return real aggregates or display “unavailable”; never equate an absent field with a measured zero. Keep cost unavailable until a supported cost contract exists.

### F06 — P2 / Medium: signaling claims forwarding without an engine bridge

**Evidence:** In fake mode or without a usable engine signaling URL, [backend/src/control_plane/api/routers/calls.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/calls.py:1103) echoes `handoff.signaling.forwarded` without forwarding the message anywhere.

**Impact:** A protocol consumer receives misleading acknowledgements and can remain in negotiation without media. The current frontend only marks media connected from peer-connection state; this review does **not** claim the echo falsely sets the UI to connected.

**Repair/acceptance:** Return an explicit media-unavailable error and close the unsupported signaling path, or define a clearly non-media simulation protocol. Preserve and test the real HTTP/WebSocket bridge separately.

### F07 — P2 / Medium: a PostgreSQL concurrency regression is outside the advertised integration gate

**Evidence:** [backend/tests/test_campaign_enrollment_postgres.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/tests/test_campaign_enrollment_postgres.py:25) is Docker/PostgreSQL-gated. The explicit file list in [scripts/verify_p0_p1.sh](/mnt/nvme1tb/repos/voice-agent-v5/scripts/verify_p0_p1.sh:104) omits it. The ordinary backend suite skips it, so running the advertised combined workflow does not execute that regression.

**Repair/acceptance:** Include it in the integration selection and add a test that verifies gate completeness. Also expand enrollment coverage beyond the current 3/13-lead query-budget cases: cross the 500-row batch boundary, exact multiples, default/empty filter fallback, explicit status filtering, and already-enrolled records. These are coverage gaps, not proof the batching implementation is incorrect.

### F08 — P3 / Low: optional lead filters are dereferenced unconditionally

**Evidence:** [frontend/frontend-mookup/src/api/services/leads.ts](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/services/leads.ts:22) declares filters optional but accesses `filters.status` directly. The independent frontend reviewer reproduced `leadsApi.list("est_probe")` failing with TypeError before transport; a paginated call passed.

**Scope:** The currently routed LeadsQueue supplies pagination, so this is a latent helper bug rather than a broken routed list.

**Repair:** Default filters to an empty object and add a regression. Incrementally enable strict null checking; [frontend/frontend-mookup/tsconfig.json](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tsconfig.json:14) currently disables strict mode.

### F09 — P2 / Medium: readiness misses a missing mandatory Redis configuration

**Evidence:** [app.py:62](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/app.py:62) does not require Redis in non-development configuration, and [broker.py:123](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/broker.py:123) reports no readiness issues when its URL is absent. Yet [login_limiter.py:67](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/auth/login_limiter.py:67) rejects every login outside development without Redis. Separate API/worker processes also cannot exchange events through their independent memory brokers.

**Bounded reproduction:** With otherwise valid inert production settings and no Redis URL, configuration issues were `[]`, broker readiness issues were `[]`, while the login limiter returned `login_rate_limit_unavailable`. This probe did not contact a network service; it validates the missing guard, not a deployed outage. Provided staging Compose does configure Redis.

**Repair/acceptance:** Require and check the dependencies actually needed by production authentication and cross-process delivery. Add a missing-Redis readiness regression; do not weaken authentication's fail-closed behavior.

## Architecture and compatibility risks

### Contract consolidation is unfinished, but current provider routing is not proven broken

The ADR selects v1 for P0/P1 ([docs/adr/0001-call-engine-boundary.md](/mnt/nvme1tb/repos/voice-agent-v5/docs/adr/0001-call-engine-boundary.md:18)), while v2 artifacts advertise `/api/v2/ingest/call-events` and `call.handoff`. The app registers ingest under v1 ([backend/src/control_plane/app.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/app.py:238)), and the shared event literal omits `call.handoff` ([backend/src/control_plane/schemas/ingest.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/schemas/ingest.py:140)). Some v2 envelopes are accepted through the existing v1 route.

The outbound adapter puts provider/channel in v1 metadata. The **current sibling engine explicitly consumes and validates them** at [call_engine_v1.py:35](/mnt/nvme1tb/repos/hermes-call-engine/src/opencall_engine/contracts/call_engine_v1.py:35). Therefore the historical claim that Meta/WhatsApp necessarily falls back silently to Twilio/PSTN is not supported by current source.

Choose and document the supported route/schema matrix; align executable consumer/provider tests and label unsupported contract artifacts clearly. Do not migrate versions solely to fix a routing defect that has not been demonstrated.

### Realtime is shared in part, not durable end to end

Redis now supports API/worker fanout ([backend/src/control_plane/events/broker.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/broker.py:258)). The old blanket statement “all realtime is process-local” is outdated. However SSE, handoff-media and simulation tickets remain process-memory dictionaries ([backend/src/control_plane/events/tickets.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/events/tickets.py:83)), and post-commit publication is best-effort ([backend/src/control_plane/db/session.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/db/session.py:26)). Bounded subscriber queues can drop events.

A single-process pilot is a defensible explicit tradeoff. Multiple API workers require a verified affinity/shared-ticket design. Durable replay/outbox/reconciliation becomes a release requirement if guaranteed delivery or crash recovery is promised; a Redis connection alone does not provide that guarantee.

### Legacy CRM tooling must not be confused with the new tenant-scoped gateway

The canonical gateway derives tenant context and uses org-filtered CRM operations ([backend/src/control_plane/services/tool_gateway.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/tool_gateway.py:109), [backend/src/control_plane/services/crm_adapter.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/crm_adapter.py:91)).

In contrast, retained root legacy tools still use an unwrapped service-role Supabase client ([src/voice_agent/utils/db.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/utils/db.py:515)), and knowledge reads lack org filters ([src/voice_agent/tools/crm_knowledge.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/tools/crm_knowledge.py:54)). Legacy startup caches tools without a per-call tenant ([src/voice_agent/app.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:177)). This is a conditional cross-tenant risk if the legacy path is enabled against shared multi-org data, **not** a finding against the new gateway. Keep that compatibility path disabled/isolated or migrate it through the governed boundary before offering it as multi-tenant.

## What is already good

- **Clear ownership:** control-plane owns users/tenants, product state, campaigns and projections; OpenCall owns provider/media execution. Frontend calls the control-plane. Keep this separation.
- **Real product workflows:** tenant/member administration, agent version drafting/publishing/rollback, lead CSV import/pagination, call artifacts, campaigns, API keys and operational reports have implemented API paths and meaningful local tests.
- **Governed tools:** call-bound tenant resolution, explicit policy/schema pins, audit reservation before external effects, CRM read/write switches and org-scoped adapter queries.
- **Safer client lifecycles:** tenant-partitioned query keys, stale-auth/download protection, opaque one-time SSE tickets, bounded reconnect behavior and owned WebRTC cleanup.
- **Honest capability gates:** many unsupported integrations and live operations report unavailable or require explicit configuration rather than silently simulating success. F05/F06 are exceptions to close.
- **Useful optimization already implemented:** campaign enrollment selects IDs in bounded batches and uses conflict-safe inserts instead of per-lead query loops ([backend/src/control_plane/services/campaign_service.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/campaign_service.py:138)). Frontend operational pages are lazy-loaded ([frontend/frontend-mookup/src/App.tsx](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/App.tsx:8)).
- **Build evidence:** the successful browser check measured 249,466 bytes of initial JavaScript, 799,695 bytes total, 53 chunks, and no eager operational page modules. These are bundle measurements, not production latency claims.

## Maturity map: missing versus deliberately deferred

| Capability | Current state | What closes the end |
| --- | --- | --- |
| Tenants and membership | Real CRUD and role administration | Complete invitation delivery/acceptance/expiry; end-user recovery |
| Agents and versions | Real draft/publish/rollback and tool policy | Effective-policy presentation; live call-path qualification |
| Leads and campaigns | API-backed operational paths | UI freshness, complete batch/concurrency gates, pacing/soak evidence |
| Calls and artifacts | Projected engine lifecycle, authenticated transcript/recording paths | Real provider callback/media/artifact acceptance |
| Handoff and browser voice | Ticket/proxy/peer-control implementation | Fresh queue, truthful unsupported states, real WebRTC/Coturn/reconnect evidence |
| Agent simulator | API-backed but UI forces fake provider | Do not treat it as live LLM/speech qualification |
| Knowledge | Tenant-scoped textual lookup in canonical gateway; frontend management placeholder | Product UI/content governance if in launch scope; external vector RAG remains deferred |
| Integrations | Catalogue/status exists; connect endpoint returns unavailable | Email/calendar/messaging/MCP adapters only if explicitly selected for release |
| Reports and profile | Operational analytics/export; profile read-only | Representative-data budgets, truthful metrics, selected editing workflows |
| Production operations | Staging shape, migrations, local gates exist | Dated deploy, live credentials/media, rollback/restore, SLO/soak and alert evidence |

Concrete missing paths: password reset raises capability-unavailable at [backend/src/control_plane/api/routers/auth.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/auth.py:157); new-user invitations only persist `pending` at [backend/src/control_plane/api/routers/users.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/users.py:195); integration connect is unavailable at [backend/src/control_plane/api/routers/integrations.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/api/routers/integrations.py:84); AgentTest requests `provider_mode: fake` at [frontend/frontend-mookup/src/pages/agents/AgentTest.tsx](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/pages/agents/AgentTest.tsx:38).

Billing/cost/help pages, some obsolete service wrappers, and preview assets remain unrouted or disabled. They should be removed, explicitly deferred, or finished—not counted as delivered capabilities. Do not reintroduce intentionally removed in-repo vector RAG as routine consolidation.

## Optimization order

1. **Correctness and freshness first.** Close the runtime, operator-state and readiness findings before spending time on cosmetic refactors.
2. **Reduce redundant I/O.** Call detail/transcript/recording hooks repeat call-ownership GETs; reuse an authenticated tenant-scoped cached parent without weakening access checks. Coalesce realtime invalidation rather than issuing overlapping refetches.
3. **Measure database work.** Operational analytics performs six sequential aggregate queries ([backend/src/control_plane/services/report_service.py](/mnt/nvme1tb/repos/voice-agent-v5/backend/src/control_plane/services/report_service.py:40)). Profile with representative PostgreSQL data before combining scans/indexing/caching; do not concurrently use one AsyncSession as a shortcut.
4. **Protect audio/event-loop latency if legacy support remains.** The async legacy outbound route calls a synchronous Twilio request ([src/voice_agent/app.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/app.py:1029), [src/voice_agent/services/outbound.py](/mnt/nvme1tb/repos/voice-agent-v5/src/voice_agent/services/outbound.py:127)); runtime management also calls the synchronous Docker SDK. Move blocking work off the event loop or retire the unsupported path. No load-test latency numbers were established here.
5. **Reduce maintenance surface last.** Remove dead routes/wrappers, align frontend types with response schemas, and gradually extract lifecycle/orchestration from oversized calls/campaign/runtime modules behind existing regression tests. Avoid a large rewrite while the release boundary is still moving.

## Recommended closure sequence and definition of done

1. **Finish safety/state boundaries.** Platform-owned runtime provisioning; old-row handling; truthful drain/resume; no fake forwarding. Exit: focused positive/negative tests plus full backend green.
2. **Finish the operator workflow.** Handoff arrival/update/expiry without reload; campaign mutation readback; no invented metrics; role and tenant-change regressions. Exit: browser tests assert remote changes and actual resulting states.
3. **Freeze the supported contract and feature scope.** Record canonical OpenCall version/route compatibility; separate preview/deferred features from launch requirements; maintain explicit legacy support boundaries.
4. **Capture a reproducible release.** Important local inputs are still untracked: root/backend uv locks, frontend manifests/lock, contract assets, Alembic revisions and the verification script. A clean checkout of HEAD cannot reproduce this workspace. Curate the release inputs, resolve the intended publishing destination, and make the combined multi-repo gate mandatory in CI. No Git staging, commit, remote change or push was performed in this review.
5. **Qualify the frozen candidate.** Run all local integration/image gates against the exact candidate, then authorized staging/live Twilio/Meta, browser/Coturn, CRM and campaign scenarios; capture versions/config, rollback and observed outcomes. Existing readiness documentation correctly says no capability is production-certified ([docs/certification/p1-readiness-matrix.md](/mnt/nvme1tb/repos/voice-agent-v5/docs/certification/p1-readiness-matrix.md:5)).

The strongest counterargument to release is not lack of features: it is that a green local UI and many passing tests coexist with an unfinished platform boundary, operational-state inconsistencies, untracked release inputs, and missing live qualification. Fix and prove those seams before expanding feature breadth.

## Review-only change record

Only this report was added by the review. No application-source repairs, simplifications, dependency updates, commits, deployment changes or live provider/CRM writes were made. Test/build caches and temporary fixture output were generated by verification.
