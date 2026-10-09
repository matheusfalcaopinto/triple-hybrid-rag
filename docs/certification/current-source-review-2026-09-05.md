# Current source review — 2026-09-05

Follow-up: the [tenant workflow closure](tenant-workflow-closure-2026-09-05.md)
records repairs and a later 49/49 frontend gate. Findings 2, 3 and 7 below are
the earlier snapshot, now resolved by that bounded follow-up. The remaining
product, compatibility-runtime and release findings are not closed by it.

Later [membership closure](membership-workflow-closure-2026-09-07.md) supersedes
the member-administration portion of finding 6 and records a fresh **51/51**
frontend gate. Its onboarding/recovery limitations and the broader release/live
requirements remain open. The assessment below is retained as the dated review
snapshot, not a claim that the current frontend gate is still red.

## Assessment

This repository is a substantial **local integration candidate**, not just the
old frontend mockup and control-plane skeleton. Its product/engine separation is
worth keeping. It is **not ready to be called a finished or production-certified
project**: the current frontend gate is red, account workflows are incomplete,
and release reproducibility and deployed-provider evidence remain open.

This report reviews the current working tree, including unfinished tenant work
and untracked application files. It supersedes the earlier review's all-green
frontend result and its now-repaired auth/detail/SSE findings. It does not
attribute the entire worktree diff to this task or recommend discarding it.

## Findings, ordered for closure

### 1. P1 / HIGH, conditional — Root WhatsApp media is not an implemented launch path

The root transport exposes `input_processor()` and `output_processor()`, but the
bot calls `input()` and `output()`. Its outbound audio method is a `pass`.
Separately, generated WhatsApp audio raises `NotImplementedError`.

Evidence: [transport interface](../../src/voice_agent/transports/whatsapp_webrtc.py#L186),
[outbound audio](../../src/voice_agent/transports/whatsapp_webrtc.py#L259),
[pipeline](../../src/voice_agent/bot.py#L452),
[audio stub](../../src/voice_agent/services/whatsapp_voice.py#L31).

Impact: enabling this compatibility path cannot deliver the expected
bidirectional call. This is an implementation defect, not merely absent live
certification. It does **not** establish the same defect in the separate
canonical OpenCall engine. Keep the path unavailable, or explicitly support it
with transport-contract and real bidirectional-media tests.

### 2. P1 / HIGH — Tenant isolation changes are not a complete user journey

The header still displays only a static establishment name and role. Source
search finds no application consumer of `setCurrentEstablishment`,
`refreshUser`, or `workspaceRevision` outside `AuthContext`. The protected
layout does not use the revision to remount tenant-owned page state. Creating
an establishment invalidates establishment lists, but does not refresh the
authenticated membership collection.

Evidence: [header](../../frontend/frontend-mookup/src/components/Layout.tsx#L170),
[protected layout](../../frontend/frontend-mookup/src/App.tsx#L98),
[creation](../../frontend/frontend-mookup/src/pages/establishments/EstablishmentNew.tsx#L31),
[creation cache invalidation](../../frontend/frontend-mookup/src/api/hooks/useEstablishments.ts#L43).

Dynamic evidence: the complete frontend suite returns **34 passed, 1 failed**.
The real-API product smoke fails waiting for the `Active establishment` selector.
The existing core-screen checks finish without browser errors, failed requests,
or unexpected HTTP errors before this missing workflow is reached.

Close this as one feature: visible selection and access refresh; canonical
membership/role reconciliation; explicit unsaved-work and pending-write behavior;
tenant-owned form/media teardown; safe destination/focus; and real admin-in-A /
viewer-in-B browser coverage. Direct CSV and recording downloads also need an
ownership/cancellation policy: their current promises can still trigger a file
download after the page has been left. See
[CSV export](../../frontend/frontend-mookup/src/pages/reports/ReportsExport.tsx#L22)
and [recording download](../../frontend/frontend-mookup/src/pages/calls/CallDetails.tsx#L47).
This is workflow/state correctness, not a demonstrated backend authorization bypass.

### 3. P2 / MEDIUM — An old 401 response logs out a newer session

`apiFetch` clears the currently stored token and dispatches `auth:logout` for
every authenticated 401, without checking which session sent the request.
The new `AuthContext` response-generation guards cannot prevent this earlier
side effect in the API client.

Evidence: [client.ts:93](../../frontend/frontend-mookup/src/api/client.ts#L93).
An isolated execution of the current transpiled client reproduced:

```text
request Authorization: Bearer old-session
stored token replaced with: new-session
old response released: HTTP 401
result: stored token null; auth:logout dispatched
```

Retain the sending session/token identity and invalidate authentication only
if that request still owns the active session. Cover old success and old error
responses across logout/relogin, not only delayed `/auth/me` success.

### 4. P2 / MEDIUM, conditional — Root context prefetch has split ownership

The aggregators retain the initial conversation context, while delayed CRM
prefetch queues a newly constructed system-only context. Post-call processing
reads the original object. The injection task is also fire-and-forget rather
than owned and cancelled by the call lifecycle.

Evidence: [initial context](../../src/voice_agent/bot.py#L364),
[replacement context](../../src/voice_agent/bot.py#L524),
[unowned task](../../src/voice_agent/bot.py#L547),
[post-call reader](../../src/voice_agent/bot.py#L709).

The source establishes distinct context objects; persistence of CRM enrichment
across later turns is not proven. If this compatibility runtime remains
supported, update one owned conversation context and test delayed CRM results
after several turns and after disconnect. Do not count a queued frame as proof
that the retained conversation was enriched.

### 5. P2 / MEDIUM, conditional — Root outbound calls block the event loop

The async HTTP handler directly invokes a synchronous service, which calls
`client.calls.create(...)`. Provider latency therefore blocks this event loop
when the legacy runtime path is enabled.

Evidence: [async caller](../../src/voice_agent/app.py#L1021),
[synchronous provider I/O](../../src/voice_agent/services/outbound.py#L127).
Move blocking work off the loop with bounded concurrency, or retire the route
in favor of the canonical engine. Verify with a delayed provider stub plus a
concurrent heartbeat/health request. No live latency benchmark was run here.

### 6. Product gap — Membership onboarding and account recovery remain unfinished

Existing-user membership addition and tenant-scoped role updates exist. A
new-user invitation truthfully returns `pending`, but there is no delivered or
accepted invitation journey. Password reset is explicitly unavailable. Dormant
frontend membership wrappers use `/members` and `member`, whereas the backend
contract uses `/users` and `admin/operator/viewer`.

Evidence: [invitations](../../backend/src/control_plane/api/routers/users.py#L120),
[stale wrappers](../../frontend/frontend-mookup/src/api/services/establishments.ts#L67),
[recovery capability](../../backend/src/control_plane/services/capabilities.py#L170).

Choose a supported first-launch provisioning/recovery contract. Either provide
the full account journey, or explicitly launch with administrator-provisioned
accounts and a documented recovery process. A stored invitation row is not
completed onboarding. Do not wire the obsolete wrappers into a new UI unchanged.

### 7. P2 / MEDIUM — The new tenant test waits for selection before handling its dialog

The acceptance helper starts listening for a dialog, then awaits `selectOption`,
and only afterwards accepts the dialog. A synchronous `window.confirm` in the
selection handler prevents `selectOption` from completing until that dialog is
handled. Thus the helper will time out once the selector is implemented.

Evidence: [acceptance helper](../../frontend/frontend-mookup/tests/product.browser.test.mjs#L872).
An isolated Chromium 139 native-select/confirm diagnostic confirmed that the
selection promise remained pending while the dialog was unhandled and resolved
after acceptance. Handle the dialog concurrently with the selection action;
review the keyboard helper's analogous ordering too. Today's suite stops earlier
at the missing selector, so this is a separately reproduced next-gate defect,
not the cause of the current full-suite failure.

## Release and architecture gates

**Release readiness remains blocked independently of the code fixes above.**

- Git inspection reports 427 status entries and 289 modified/deleted tracked
  files; essential source, tests, manifests and migrations are untracked. The
  tested worktree is not the contents of a clean checkout of HEAD.
- Root and backend images install from `pyproject.toml`, not the tested lock
  resolution; the backend ignores `uv.lock`. See [root image](../../Dockerfile#L14),
  [backend image](../../backend/Dockerfile#L7), and [ignore rule](../../backend/.gitignore#L158).
- No conventional repository CI workflow was found. Verification scripts exist,
  but mandatory release execution and portable browser provisioning remain open.
- `origin` currently names `matheusfalcaopinto/triple-hybrid-rag`. This is an
  unresolved publishing destination, not permission to change the remote.
- Redis shares event fanout, but SSE/media tickets remain process-local. Keep
  the documented single-API-process/replica topology until shared ticket
  ownership is implemented and tested. See [ticket store](../../backend/src/control_plane/events/tickets.py#L82).
- Twilio/Meta calls, browser/Coturn media, CRM writes, representative migration,
  campaign soak, deployed readiness and rollback still need dated evidence.
  Local fake-provider tests cannot satisfy those gates. See the
  [readiness matrix](p1-readiness-matrix.md).

## What is good and should be preserved

| Area | Current strength | Evidence boundary |
| --- | --- | --- |
| Product/engine boundary | Product owns tenants, CRM, campaigns and projections; OpenCall owns providers, media and call lifecycle. | [ADR](../adr/0001-call-engine-boundary.md); avoid recreating a second primary engine. |
| Campaign correctness | Durable reservation precedes engine dispatch; leases and row locks address competing workers. | [service](../../backend/src/control_plane/services/campaign_service.py#L609); PostgreSQL concurrency tests exist, not rerun in this review refresh. |
| Tool safety | Tenant comes from the call, model-supplied tenant arguments are rejected, and policy/schema/audit controls precede side effects. | [gateway](../../backend/src/control_plane/services/tool_gateway.py#L347); focused internal-tool tests pass locally. |
| Reports | Real tenant/window-bounded aggregates, zero-filled UTC buckets and known-zero preservation. | [report service](../../backend/src/control_plane/services/report_service.py#L29); fresh API and core browser checks pass. |
| Account backend | Tenant-scoped role updates and last-admin protection are implemented. | [role update](../../backend/src/control_plane/api/routers/users.py#L139); fresh account tests pass. |
| Frontend lifecycle | Canonical membership selection, stale auth-success rejection, tenant-aware detail keys/ownership checks, and stale SSE message guards now exist. | Auth/SSE rendered tests pass; detail checks have static coverage. Full tenant browser journey is still red. |
| Honest feature gates | Unsupported capabilities are explicitly unavailable/candidate rather than fabricated successes. | [capability registry](../../backend/src/control_plane/services/capabilities.py). |

The former split selected-role state and missing SSE message guards should no
longer be repeated as unchanged findings. The relevant repairs are present.
Their existence does not close the missing UI integration or old-401 race.

## Optimization and maintainability

1. **Concrete query-shape problem:** campaign enrollment materializes all
   eligible leads and performs a separate existence query per lead.
   [campaign_service.py:156](../../backend/src/control_plane/services/campaign_service.py#L156).
   Prefer chunked/set-based enrollment while preserving uniqueness and accurate
   totals; add query-count and representative-volume tests. No elapsed-time
   production measurement was made.
2. **Measure before tuning:** operational analytics issues six sequential
   aggregation queries over the same tenant/time window. The inspected model
   and migrations lack a matching composite tenant/time index.
   [report_service.py:40](../../backend/src/control_plane/services/report_service.py#L40).
   Obtain representative PostgreSQL plans before selecting an index or
   consolidating SQL. Do not parallelize work on the same `AsyncSession`.
3. **Measured frontend shape:** production initial JavaScript is 246,766 bytes;
   total JavaScript is 786,995 bytes over 52 chunks, with no eagerly loaded
   operational-page modules. These are uncompressed artifact sizes, not network
   transfer or perceived latency. Lazy routing is useful; p95/p99 and capacity
   remain unmeasured.
4. **Small follow-up:** new detail ownership checks refetch the parent separately
   for detail, transcript/versions/stats and recording. Reuse an authoritative
   tenant-keyed parent query where practical, without removing ownership checks.
5. **Maintainability:** the old generated project guidance still describes
   missing manifests/migrations and obsolete SSE authentication. Refresh those
   factual maps alongside the release snapshot. Avoid a broad rewrite of the
   large call/campaign modules during closure; extract tested cohesive boundaries
   when behavior work requires it.

Wildcard Redis subscriptions and durable outbox/HA are future scaling concerns,
not reasons to expand the current launch scope before measuring demand.

## Verification of this current state

| Check | Fresh result |
| --- | --- |
| Full frontend `npm test` | **34 passed, 1 failed**, no skips; missing tenant selector |
| Frontend TypeScript | Passed |
| Production frontend build, executed by product smoke | Passed; Chromium 139.0.7249.0 |
| Backend account/report/dashboard/call-security/internal-tool tests | 61 passed |
| Root recording/lifecycle/runtime-security/knowledge tests | 57 passed; 9 dependency deprecation warnings |
| Scoped root/backend Ruff and mypy gates | Passed; 52 root and 98 backend typed source files; Ruff configuration warning |
| Tracked diff whitespace check | Passed |
| Old-session 401 diagnostic | Reproduced current-token deletion and logout |
| Native select/dialog diagnostic | Confirmed selection waits for dialog acceptance |

Browser smoke uses a real isolated migrated SQLite backend and production
frontend bundle, with fake/disabled external integrations. Auth/SSE/media-hook
tests use controlled browser fixtures; they are not real microphone, TURN or
provider certification. The tenant smoke stops before B-selected assertions, so
those later assertions and screenshots are **not verified** by this run.

Broader results in [the earlier correction checkpoint](review-closure-2026-09-05.md)
are historical evidence, not a fresh pass for these changed frontend files.
The full Python suites, Docker/PostgreSQL/Redis/engine integration suites,
container builds and deployed/live tests were not rerun in this review refresh.

The source/test/script/contract fingerprint at 22:32 UTC is
`de5ece9f5c4981f8649dfb726b75150fddac5ab6fd4971363467b3a9b89d0205`
over 394 files under `src/voice_agent`, `tests`, `tool_tests`, `scripts`,
`backend/src/control_plane`, `backend/tests`, frontend `src`/`tests`, and
`contracts`. This is an inventory hash, not a claim every file received line-by-line
review; it excludes installed dependencies and deployment environment/configuration.

The system partition has only about 104 MB available. Test temporary data used
the NVMe repository drive; no unrelated storage cleanup was performed.

## Recommended finish order

1. Finish tenant switching as one end-to-end workflow and fix the old-session
   401 race; restore the complete frontend gate to green.
2. Complete membership administration and settle first-launch account
   provisioning/recovery acceptance criteria.
3. Capture reviewed source/lockfiles/migrations, confirm publishing destination,
   make builds reproducible and existing cross-repository gates mandatory.
4. Keep root compatibility paths unavailable unless explicitly supported; make
   the canonical product/OpenCall launch path unambiguous.
5. Obtain authorized deployed provider/media/CRM, migration/rollback and soak
   evidence. Optimize measured bottlenecks against explicit latency/capacity goals.

External RAG, additional providers, public MCP/SDK, billing, messaging/email/calendar,
HA/outbox and disaster recovery remain separate scope decisions in the
[backlog](../remaining-backlog.md), not incidental prerequisites to implementing
the selected local product.

## Independent review synthesis

- The independent code-reviewer returned **REQUEST CHANGES** for the current
  frontend slice: one HIGH missing tenant UI integration and one MEDIUM stale-401
  session race. It independently passed TypeScript and nine focused auth/SSE/detail
  tests. Those nine overlap the complete frontend run above; they are not added
  to its count.
- The independent architecture lane returned **BLOCK** for the incomplete
  multi-establishment workspace integration. BrowserRouter/provider/shell nesting
  is present; that does not make the missing selector, revision-driven teardown,
  or access-refresh UI complete. This is not a recommendation to rewrite the
  product/engine architecture or remove a failing acceptance test.
- A separate bounded backend reviewer inspected/queried 20 source/test files,
  confirming the campaign/tool/report/event strengths and the enrollment and
  reporting optimization candidates. It did not run production benchmarks.
- The primary review additionally reproduced the native-dialog test ordering
  problem and rechecked the retained root-runtime/release findings against source.

**Combined verdict: REQUEST CHANGES before calling this project finished or
release-ready.** The immediate active-product work is tenant/account integration
and a green reproducible build/test snapshot. Conditional compatibility-runtime
issues and separately authorized live certification must remain visibly distinct.

This review refresh added this report and ran isolated diagnostics; it made no
additional application edits or simplifications. The pre-existing in-progress
tenant source/test changes remain incomplete and are not described as finished.
No dependency installation, commit, push, remote change, deployment, live call,
provider activation, real CRM write or unrelated cleanup was performed here.
