# Consolidation closure checkpoint — 2026-09-07

Later checkpoint: [handoff contract closure](handoff-contract-closure-2026-09-07.md)
supersedes this document's unresolved browser URL and permanent-error test status.
This document retains the preceding frozen-source evidence and historical findings.

## Assessment and scope

The repository is a substantial locally integrated product candidate, not just a
backend skeleton and frontend mockup. The full-project release recommendation
remains **REQUEST CHANGES / production BLOCK**. Passing this repair batch does not
complete the C01–C15 project objective or qualify live provider/media/CRM paths.

This checkpoint supersedes the open-defect/test status of F01–F09 in
[the preceding review](repository-consolidation-review-2026-09-07.md), which remains
an historical pre-repair record. That review's architectural risks remain open
unless explicitly addressed below. This is risk-focused review and verification,
not an exhaustive security certification or an every-line audit.

Checkout: `vector-rag`, HEAD `2961acb77a092ac504241169e7d461eb23d12352`, with
pre-existing tracked and untracked user changes preserved. The current tracked
diff spans 292 files; this is **not** the number of files independently audited and
does not include untracked implementation files. No commit, push, dependency
upgrade, deployment, provider call or live CRM write was performed in this batch.

## Closed locally

| Prior finding | Current implementation and evidence |
| --- | --- |
| F01: tenant Docker provisioning | Platform-superuser-only creation; public body is strictly empty; image/environment are server-owned; reserved keys are rejected case-insensitively before Docker; platform environment is not persisted in runtime rows. Shared persisted-row validation covers lifecycle operations, worker polling and legacy inbound routing. See [runtime manager](../../backend/src/control_plane/services/runtime_manager.py#L23), [creation](../../backend/src/control_plane/api/routers/runtimes.py#L107), and [worker](../../backend/src/control_plane/workers/worker.py#L69). Final provisioning suite has 107 cases, all included in the passing backend run. |
| F02: false drain/resume success | State changes require `success is True`; upstream errors, malformed results and non-boolean truthy values return 502 without changing stored state. See [drain/resume](../../backend/src/control_plane/api/routers/runtimes.py#L263). |
| F03: stale handoff queue | Five-second tenant-scoped polling while observed, including background tabs; transient failures retain bounded retries and continued polling; permanent auth/tenant errors stop. Rendered tests exercise arrival, claim/removal, expiry/removal, 503 recovery, tenant switch and unmount. See [queue hook](../../frontend/frontend-mookup/src/api/hooks/useCalls.ts#L120). |
| F04: stale campaign list | Pause/resume invalidate list and detail through the same helper; rendered list actions verify the server readback. See [campaign hooks](../../frontend/frontend-mookup/src/api/hooks/useCampaigns.ts#L35). |
| F05: invented establishment metrics | API returns real grouped member/agent counts; missing metrics and unsupported cost display Unavailable. Counts include all agents, not a fabricated active-agent measure. See [aggregates](../../backend/src/control_plane/api/routers/establishments.py#L58). |
| F06: fake signaling forwarding | Missing/non-HTTP bridge fails explicitly with `handoff_media_unavailable` and closes; acceptance is emitted only after the engine socket connects. Authenticated bidirectional forwarding retains a positive test. See [signaling](../../backend/src/control_plane/api/routers/calls.py#L1094). |
| F07: missing PostgreSQL gate | Campaign enrollment PostgreSQL tests are selected by the integration gate; a verification-fence test detects omitted `test_*_postgres.py` suites. Coverage includes 500/501/1001 records, existing enrollments, repeat calls, filter precedence and concurrent enrollments. See [gate](../../scripts/verify_p0_p1.sh#L104). |
| F08: omitted lead filters crash | Optional filters normalize to an empty object before serialization; regression also verifies tenant scope. See [lead service](../../frontend/frontend-mookup/src/api/services/leads.ts#L22). |
| F09: missing Redis not reflected in readiness | Non-development configuration requires Redis, preserving fail-closed login behavior. Missing/configured Redis and development controls are tested. See [readiness](../../backend/src/control_plane/app.py#L79). |

Security-fix workflow: independent prepatch boundary investigation; failing
regressions before source edits; lint/type checks followed by negative and
legitimate-control tests; fresh read-only candidate bypass review. No surviving
tenant-reachable bypass was reported in that bounded candidate review. This does
not establish container isolation or safety against an external Docker administrator.

Runtime compatibility is deliberately explicit: unsafe old rows are quarantined
from active use, not silently migrated or automatically stopped. Authorized stop
remains available only for canonical tenant container identities. Changing the
configured image or port pool requires review of old records. Demo inventory rows
are not grandfathered as real running containers. See [runtime guidance](../../backend/README.md#L79).

## Final local verification

| Gate | Observed result |
| --- | --- |
| Root | 343 passed, 8 opt-in skips; contract manifest and whitespace checks passed |
| Backend | 576 passed, 41 opt-in skips, 2 deprecation warnings; 327.11 seconds |
| Frontend | 57 passed, zero failed/skipped; 73.69 seconds |
| Frontend static/build | Final `npx tsc --noEmit` and `npm run build` passed |
| Sibling OpenCall | 862 passed, 4 deprecation warnings; 212.06 seconds |
| PostgreSQL integration | 34 passed |
| Redis/auth integration | 45 passed |
| Separate product/engine integration | 9 passed |
| Shipped nginx integration | 3 passed |
| Release images | 3 passed; root runtime, backend and frontend image checks |
| Python static analysis | Root/backend Ruff passed; Mypy passed for 52 root and 101 backend files |
| Release inputs | Python locks current; npm direct manifest specifications agree |

Opt-in suites were also exercised through the separate integration and image
targets. Counts overlap ordinary tests; do not add them into a unique-test total.
Each target completed, but there was **no fresh uninterrupted `all` invocation**.
Application source was frozen before final owning-package runs; the final
operator source modification preceded the release-image fixture copy. Browser
test-file follow-ups do not ship inside the frontend image.

The frontend smoke uses a production bundle and isolated real backend APIs.
Operator-state and signaling regressions additionally use controlled HTTP/media
doubles; those are not evidence of actual provider or browser audio transport.
Measured JavaScript: 249,469 initial bytes, 800,378 total bytes, 53 chunks, no eager
operational-page modules. This is a bundle measurement, not a latency benchmark.
Chromium: 139.0.7249.0.

Earlier frontend aggregate attempts had fixture-initialization timeouts. The final
57-test run passed; the earlier timeout's root cause is not established and it is
not being labeled fixed. Root tool validation returned no schema issues and an
empty execution-results list: no real tool-invocation success is inferred.

Reproduction uses `scripts/verify_p0_p1.sh` targets `root`, `frontend`, `static`,
`release-inputs`, `integration`, `release-images`, `opencall`, plus the backend's
`.venv/bin/python -m pytest -q --tb=line --show-capture=no` with `PYTHONPATH=src`.
This run used short temporary path `/mnt/nvme1tb/runtime-fix.kVCG0O` and existing
Playwright/Chromium installations; no dependency install was required.

## Remaining issues and completion order

### New high-priority integration finding: browser handoff uses the engine URL

The independent code review found a defect not closed by F06's truthful proxy
behavior. The real engine returns `/v2/handoffs/{engine_handoff_id}/signaling` at
`hermes-call-engine/src/opencall_engine/api/calls.py:1488`. The control plane stores
this at [calls.py:971](../../backend/src/control_plane/api/routers/calls.py#L971)
and exposes it unchanged at [calls.py:600](../../backend/src/control_plane/api/routers/calls.py#L600).
[HandoffsQueue.tsx:52](../../frontend/frontend-mookup/src/pages/handoffs/HandoffsQueue.tsx#L52)
passes it to [the URL builder](../../frontend/frontend-mookup/src/api/services/calls.ts#L331),
which resolves it against the API origin, not the product handoff proxy route.

**Confirmed bounded reproduction:** executing the current TypeScript helper with
API base `https://control-plane.example/api/v1` and inert input
`/v2/handoffs/engine-handoff-1/signaling` produces
`wss://control-plane.example/v2/handoffs/engine-handoff-1/signaling?ticket=inert-test-ticket`.
The actual control-plane route is
`/api/v1/calls/handoffs/{product_handoff_id}/signaling`. No network connection was
made. This is a wrong-path failure, not proof that an unauthorized engine accepted
media. The fake engine masks it by returning the control-plane-shaped URL at
[call_engine.py:370](../../backend/src/control_plane/services/call_engine.py#L370).

**Required repair:** keep the engine endpoint internal; return/build the canonical
control-plane browser endpoint and test claim-to-browser dialing with real
HTTP-engine-shaped response data. Assert the opened socket uses the product
handoff ID and ticket proxy, never the raw engine path. This remains **HIGH / P1**,
unfixed in this checkpoint. Passing the current fake-provider smoke does not
prove the real handoff browser path.

### Other remaining findings and release requirements

1. **P1 release blocker — immutable release/CI evidence.** Both Python locks and
   frontend package/lock files are still untracked (`git ls-files --error-unmatch`
   rejects all four). No `.github` directory exists. Local images are useful
   evidence but are not a committed/reproducible release snapshot or published CI.
   Resolve the intended repository before any publication; stage/commit/push only
   with appropriate authority. Capture the two-repository compatibility revision.
2. **P1 if advertised — v2 contract mismatch.** [OpenAPI](../../contracts/call-engine/v2/openapi.yaml#L95)
   advertises `/api/v2/ingest/call-events`; [the app](../../backend/src/control_plane/app.py#L240)
   registers v1. The v2 envelope advertises `call.handoff`, absent from
   [the event literal](../../backend/src/control_plane/schemas/ingest.py#L140).
   Publish one supported route/schema matrix and test its executable contracts;
   clearly mark unsupported artifacts or implement their required behavior.
   The sibling's current v1 adapter consumes provider/channel metadata: a silent
   Meta-to-Twilio fallback is **not** a confirmed current finding.
3. **P1 for enabled legacy deployment — runtime topology and CRM isolation.**
   Canonical runtime URLs remain loopback host ports. This is unqualified for
   separately containerized API/worker services and for provider-reachable media;
   the governance repair does not solve routing. Legacy service-role CRM tools
   are distinct from the org-scoped gateway and must remain isolated/disabled
   against shared multi-org data until that path is qualified.
4. **P2 / architecture WATCH — distributed state guarantees.**
   [Tickets](../../backend/src/control_plane/events/tickets.py#L83) remain in memory;
   [post-commit notifications](../../backend/src/control_plane/db/session.py#L26)
   are best-effort. Redis fanout is real, but does not make tickets shared or events
   durable. Specify single-API operation or implement/test shared ticket consumption;
   add replay/outbox only where delivery/crash guarantees require it.
5. **Product completion gap — onboarding/recovery.** Invitations are pending
   records, not delivered/accepted invitations. Expiry, replay/deduplication,
   password reset and account recovery remain explicit in
   [the backlog](../remaining-backlog.md#L50).
6. **Release acceptance gap — live and operations.** Twilio/Meta calls, browser
   handoff/simulation audio with Coturn, real CRM read/write, pacing/soak, production
   restore/rollback and deployed alerts/SLOs require authorized, dated evidence.
   No capability is promoted by these local tests. Preserve the entire
   [C01–C15 ledger](../../.omx/plans/finish-project-20260905.md).
7. **Low test-coverage gap — permanent queue errors.** Transient 503 recovery is
   behaviorally tested in `operatorState.browser.fixture.tsx` and its browser test.
   The new code's permanent `401/403/404/422` classification is mostly guarded by
   static assertions; add a rendered/hook 403 case proving the visible error and
   absence of repeated polling. Do not report transient recovery as untested.

## What to preserve and optimize

- Preserve control-plane/product versus OpenCall/provider/media ownership, the
  governed tool gateway, explicit capability gates and intentional embedded-RAG removal.
- Campaign enrollment already uses database-side exclusion and bounded batches
  with conflict-safe inserts; the new tests now cross its 500-row boundary. Do not
  replace this with per-lead queries or unbounded materialization.
- Establishment counts use grouped aggregate queries rather than per-tenant query
  loops. Frontend route splitting keeps operational screens out of initial JS.
- Polling costs about 12 queue reads per minute per observed page before retries.
  Measure expected operator concurrency before adding another realtime mechanism.
- Maintainability hotspots remain the 1,890-line calls router and 1,602-line
  campaign service. Extract by transaction/lifecycle boundary only after behavior
  is covered; file length alone is not a defect and does not justify a broad rewrite.
- Frontend strict mode is still off. Incremental null-safety and stronger rendered
  error-path tests offer more value than cosmetic refactoring.

## Changed-file inventory and simplifications

- Runtime: backend config, runtime schema/model, runtime manager/router, worker,
  legacy Twilio router, provisioning/security tests; frontend runtime creation type.
- Readiness/signaling: backend app, calls router,
  `backend/tests/test_readiness_signaling_boundaries.py`.
- Operator state: frontend calls/campaign hooks, lead service, handoff/establishment
  pages, API/operational/tenant/browser tests; backend establishment router/schema
  and `test_establishment_metrics.py`.
- Enrollment verification: unit/PostgreSQL enrollment tests,
  `scripts/verify_p0_p1.sh`, `tests/test_verification_fence.py`.
- Documentation: backend environment example, README and runtime PRD, bounded
  repair plan, completion ledger and this checkpoint.

Simplifications: removed public image/environment provisioning fields and their
credential persistence; reused one runtime policy guard and one campaign-state
invalidation helper; removed fake forwarding acknowledgements and invented metric
zeros. No new dependencies or broad source reformat were introduced.

## Environment cleanup

Release-image tests removed their owned containers/image tags. Sixteen exact
BuildKit records created by this verification were removed by ID, reclaiming
approximately 1.2 GB of rebuildable cache. User data, older unrelated caches and
running services were not removed. The system disk still has only about 1.3 GB
available (100% rounded usage); further heavy builds require capacity planning.

## Independent review disposition

Code-reviewer: **REQUEST CHANGES**, 42 directly inspected bounded source/test/
contract artifacts; two HIGH findings (browser handoff proxy path and v2 ingest
contract drift), one LOW finding (behavioral permanent-error coverage). The
reviewer's initial claim that transient queue recovery lacked coverage was
withdrawn after inspecting the new operator-state fixture. Compiler/static
checks were available; the optional LSP diagnostic transport later closed.

Architect's amended verdict: **BLOCK for browser handoff**, **WATCH for readiness
lag and the broader production requirements**. It independently confirmed the
three incompatible URL spaces and the fake-engine masking. Its earlier CLEAR
assessment is superseded for this slice. Backend legacy inbound routing does use
the persisted-row guard; root direct legacy ingress remains separately gated.

Combined recommendation: **REQUEST CHANGES**, with an architectural BLOCK on
browser handoff. The broader WATCH designation is not production approval:
required functionality is broken, release/live criteria remain open, and the
aggregate project goal is still active. No independent review lane is missing.

Drain/resume readiness remains eventually reconciled: the acknowledged lifecycle
status changes immediately, while health polling refreshes `is_ready`. Keep that
contract explicit; it is separate from the confirmed browser URL defect.
