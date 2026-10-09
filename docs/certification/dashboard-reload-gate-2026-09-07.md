# Initial dashboard reload gate — 2026-09-07

## Scope and result

The initial auth-backed dashboard reload smoke now waits for initial SSE-open
reconciliation before reloading. This is a test-readiness repair, not evidence
that application requests were hanging or that arbitrary reload-during-I/O is
safe. No application, backend, dependency, deployment or provider behavior changed.

The original five-second API pending-set check is preserved before and after
reload. No request is removed based on time, URL, document replacement or an
assumed abort. Current-document hangs and ordinary HTTP/network failures remain
visible. Whole-project closeout is still **REQUEST CHANGES**; C01–C15 stay active.
Bounded final recommendation: **COMMENT** (independent code review **APPROVE**,
architecture **WATCH**). The watch is the explicitly initial-only readiness
signal, not a blocker in its present call site.

## Evidence, including the rejected hypothesis

1. The historical product failure remains in
   `/mnt/nvme1tb/voice-agent-review-UmGcpk/product-dashboard-reload-diagnostic-3601764.json`:
   three calls/KPI/volume reads start before the new document's auth/me read and
   remain pending at the five-second gate. Backend access logs contain 200s.
2. A controlled loopback probe started those three fetches from EventSource.onopen
   and immediately reloaded. Independent CDP records identified the old loader.
   All three requests reached the server; replying 200 after reload still left
   both Playwright and CDP without terminal request events after five seconds.
   Probe session77983 completed its diagnostic and current-page assertions.
3. A no-page-routing control (session69647) reproduced those same three pending
   old-loader requests. That run later failed a separate assertion because the
   second CDP session had not yet observed the new request. The final fixture
   explicitly waits for that evidence. Asset interception is not established as
   the cause, so the proposed interceptor change was rejected.
4. Installed Playwright1.53.1 does use global Fetch interception when any route is
   enabled, but that fact does not explain the no-routing control. Neither a new
   loader nor a server200 proves a completed/aborted browser fetch. Relevant
   references: [CDP Network](https://chromedevtools.github.io/devtools-protocol/tot/Network/),
   [CDP Page](https://chromedevtools.github.io/devtools-protocol/tot/Page/), and
   [Playwright request lifecycle](https://playwright.dev/docs/api/class-request).

The source-backed readiness defect is narrower: the pending tracker deliberately
excludes the indefinite event stream. An empty set can therefore precede SSE
onopen, which dispatches another calls/dashboard reconciliation burst. The
initial smoke checked an empty set, performed auth/me, then reloaded without
waiting for that burst. The hook's existing Connected log occurs after dispatch
in [useSSE.ts](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/src/api/hooks/useSSE.ts:445).

## Changed test files and simplification

- [product.browser.test.mjs](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/product.browser.test.mjs:448):
  count the exact existing Connected log, and await initial reconciliation just
  before the first auth-backed reload. All tenant/SSE/error checks remain.
- [browser-request-gates.mjs](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/browser-request-gates.mjs:1):
  extract the existing pending gate without changing its behavior, allowing the
  product smoke and regression to exercise the same implementation. Add one
  initial-connection prerequisite; no generic navigation framework.
- [browserRequestGates.test.mjs](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/browserRequestGates.test.mjs:5):
  unopened SSE cannot pass readiness; missing connection fails closed.
- [requestOwnership.browser.test.mjs](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/requestOwnership.browser.test.mjs:104):
  real loopback SSE/API gates verify old requests settle before full reload,
  old-document evidence remains, and a new hung request still fails for the full
  five seconds after same-document navigation. Replying then settles normally.
- [browser-network-diagnostics.mjs](/mnt/nvme1tb/repos/voice-agent-v5/frontend/frontend-mookup/tests/browser-network-diagnostics.mjs:1):
  fixture-only CDP evidence records IDs, paths and terminal states without query
  credentials, headers or bodies. It is not a production request-ownership API.

Planning/evidence changes: `.omx/plans/dashboard-request-ownership-20260907.md`,
the full completion ledger, this report, and a separate unapproved simulator
design memo at `.omx/context/simulator-durability-design-20260907.md`.

## Verification

All browser work used existing Playwright1.53.1 and Chrome152.0.7977.82, loopback
servers and isolated temporary data. Temp files were directed to
`/mnt/nvme1tb/voice-agent-review-UmGcpk`; ambient Supabase credentials were blanked
for the product/full gates. No package installation or existing DB migration.

| Check | Result |
| --- | --- |
| Pending-only predecessor, unit regression | RED: ready instead of waiting before SSE-open |
| Pending-only predecessor, actual browser regression | RED: same readiness assertion, 0.46s total |
| Repaired focused regression batch | 3 passed, 5.52s |
| Complete frontend gate | 70 passed, 0 skipped, 74.63s; TypeScript and build passed |
| Standalone product smoke repeat | 4 passed, 26.36s total; real product case21.42s |
| Existing pending/error/secret diagnostics | All 3 included and passed in full frontend gate |
| `git diff --check` | Passed |

Full gate command (repository root):

```bash
env TMPDIR=/mnt/nvme1tb/voice-agent-review-UmGcpk \
  PLAYWRIGHT_MODULE_PATH=/usr/local/lib/node_modules/playwright \
  CHROME_EXECUTABLE_PATH=/usr/bin/google-chrome \
  SUPABASE_URL= SUPABASE_KEY= SUPABASE_SERVICE_ROLE_KEY= SERVICE_ROLE_KEY= \
  bash scripts/verify_p0_p1.sh frontend
```

Fresh full-gate reload diagnostic:
`/mnt/nvme1tb/voice-agent-review-UmGcpk/product-dashboard-reload-diagnostic-3793193.json`.
Standalone repeat:
`/mnt/nvme1tb/voice-agent-review-UmGcpk/product-dashboard-reload-diagnostic-3802844.json`.
Both were read back with reproduced=false and zero pending API requests.
Production bundle remains249470 initial JS bytes,807862 total,53 chunks and no
eager operational modules. This is not a measured voice-latency improvement.
Root348/8skip, backend979/185skip and Python static results were verified in the
preceding review turn, not rerun for this test-only change.

Final cleanup checks found no product-smoke/backend fixture process and no shared
browser-test lock. The historical redacted artifacts were retained. Root free
space was121MB; no unrelated files or caches were deleted.

### Reviewed source fingerprints

SHA-256 values identify these untracked working-tree test inputs, not a released
Git snapshot:

```text
browser-request-gates.mjs       1ef9bd2d966eb11d55ce024baa75c3620c086c4ab3e5df14cdefb64685059d27
browserRequestGates.test.mjs    c924b348d6249f36d15304c224cd13b1ee664d193ee467c63456fd6786689fd5
browser-network-diagnostics.mjs b3b9c7c5d114344a4b9ad8f9e1a21a184a7d2d12e5e498431c3a614d79257ba3
requestOwnership.browser.test.mjs b82b397bbea564c12c52dfed563ab3b439e0978bb6834daba6f0329f6dffcd17
product.browser.test.mjs       7a4bc86ed6095d0f97acd3e8ae41280650c44b295e1b6b0b2a3d56063f18c356
```

## Limits and next work

- This prerequisite is deliberately initial-dashboard-only. Its existing console
  signal is a test coupling; removing/renaming that signal must update the smoke.
  It does not establish a general document-cancellation guarantee, and future
  server events or arbitrary active-I/O reloads remain a separate test concern.
- Fixture diagnostics are one page/session, not a worker/iframe/redirect lifecycle
  tracker. They never decide which product request can be forgotten.
- Simulator create/turn reservations, failed/uncertain history and A -> B -> A
  ownership remain open. The parallel architect found no engine fetch/reconcile
  API; the proposed durable design still needs key-scope/concurrency review.
- Producer handoff continuity, process-local tickets, legacy CRM isolation,
  onboarding/recovery, tracked release/CI and live media/CRM/operations remain
  separate project requirements. No full-project, staging or production approval.

## Independent review

- Code/spec/security reviewer: **APPROVE**, zero findings; six scoped files
  reviewed plus the supporting report. Five `.mjs` files had zero LSP errors;
  scoped whitespace checks passed. The reviewer checked the parent's test
  evidence but did not claim an independently repeated browser suite.
- Architect: **WATCH**. The existing log/cumulative connection count is sound
  for this first dashboard visit but can be satisfied by an earlier connection
  if reused later. Keep the helper at this one call site. Any broader use needs
  per-document/per-connection scoping and new regressions; that work is not part
  of this repair. No unresolved blocker was found for the present narrow use.
- Deterministic synthesis: APPROVE + WATCH = **COMMENT**, not whole-project or
  production approval. The review skill's two independent lanes preserved this
  limit rather than promoting green local tests into release certification.
