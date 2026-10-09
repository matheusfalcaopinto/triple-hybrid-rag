# Product-gap closure checkpoint — 2026-09-05

Status: verified and independently reviewed local patch. The uninterrupted
`bash scripts/verify_p0_p1.sh all` finished with exit 0, recorded at 20:54 UTC.
The full project goal remains active; this is not production certification.

## Repairs

- Agent-performance totals use call-weighted, non-null duration and sentiment
  denominators. Zero values remain valid; tenant filtering is unchanged.
- Lead CSV imports read at most 5 MiB plus one detection byte and accept at most
  10,000 data rows. Exact limits, BOM, quoted/multiline values and late malformed
  rows are tested. No leads are persisted before the complete parse succeeds.
- SSE terminal call events refresh KPI queries. Initial ticket failures retry
  only network/unknown errors, HTTP 408/429 and 5xx, with at most three retries.
  Permanent errors, exhaustion, manual reset and stale tenant/disable/unmount
  timers have rendered tests.
- The dashboard clears stale Recharts tooltip state when measured width changes.
  Before repair, a 390px viewport produced a 534px document, or 896px after an
  explicit desktop hover. The repaired test passes hover/resize containment at
  390/768/1440px. The existing design is preserved without CSS clipping or new
  dependencies.
- Browser smoke waits for the lazy dashboard content before reloading and for
  the real import navigation instead of issuing a duplicate navigation. These
  changes remove the diagnosed aborted chunk/list requests without excluding
  failed requests or extending the existing API-settle deadline.
- The canonical integration gate now includes the independent PostgreSQL call
  reconciliation and CRM audit regressions. A mechanical test import-order error
  was also repaired.

## Verification

The focused changes were tested RED before repair. Reports/imports changed from
5 failures to 13 passing tests; verifier wiring changed from 1 failure to 5
passing tests. SSE permanent-error behavior failed before its classifier repair.
The active-hover/resize regression failed before the chart state repair.

| Gate | Fresh evidence |
| --- | --- |
| Root | 292 passed; 4 opt-in Docker cases skipped in the ordinary suite |
| Backend | 353 passed; 26 opt-in Docker cases skipped in the ordinary suite |
| Frontend | 30 passed, TypeScript and production build passed; Chromium 138.0.7204.168 |
| Separate OpenCall engine | 862 passed; no sibling source edits |
| Explicit integration | 2 nginx, 9 product/engine, 21 PostgreSQL and 28 Redis tests passed in the combined run, covering all 30 ordinary-suite Docker skips |
| Static/hygiene | Root/backend Ruff and Mypy passed (52/98 source files), root lock and contract hashes passed |

Integration counts overlap ordinary unit cases; do not add them as unique tests.
The tool validator returned no schema issues and no execution results, which is
schema evidence only. Actual provider, CRM and browser media operations were
disabled or fake in local checks.

Thirteen source/test/script hashes are frozen in
`../../.omx/plans/product-gap-freeze-20260905.sha256` and were unchanged afterward.
No verifier or scoped source was edited during the combined run. No test-owned
containers or proxy networks remain. Documentation updates clarify older mobile
and bundle statements without erasing historical test results.

Independent code review approved the backend/verifier slice and the frontend
slice; the latter retained the inherited chart range semantics as a low-priority
open finding. Architecture review passed the bounded repair, retained WATCH for
chart semantics and BLOCK for a production launch. The earlier browser failure
was explicitly withdrawn as stale after the current passing evidence.

## Changed files

| Responsibility | Source and regression files |
| --- | --- |
| Reports/import bounds | `backend/src/control_plane/api/routers/{reports,leads}.py`; `backend/tests/{test_reports_operational,test_lead_import}.py` |
| Realtime behavior | `frontend/frontend-mookup/src/api/hooks/useSSE.ts`; `tests/useSSE.browser.test.mjs`, `tests/useSSE.browser.fixture.tsx`, `tests/useSSE.static.test.mjs` under that frontend |
| Responsive chart/browser synchronization | `frontend/frontend-mookup/src/pages/dashboard/Dashboard.tsx`; `frontend/frontend-mookup/tests/product.browser.test.mjs` |
| Release checks/import organization | `scripts/verify_p0_p1.sh`; `tests/test_verification_fence.py`; `backend/tests/test_internal_tools.py` |
| Evidence/documentation | This checkpoint, `PROJECT_VERIFICATION.md`, the historical checkpoint notice, `docs/remaining-backlog.md`, completion plans and scoped visual verdict |

The design and visual-verdict skills kept the existing UI style and required
inspected phone/tablet/desktop evidence. The final scoped visual score is 95/100;
all 36 route/viewport measurements fit. Full accessibility is not certified.

## Still unfinished

- Dashboard range buttons currently change only the label; the chart still
  plots the latest ten calls as individual constant-one points. The KPI endpoint
  also needs a dedicated regression for a valid zero sentiment average.
- Visible tenant switching, membership/role contracts and honest invitation
  delivery status remain open.
- Broader accessibility, authenticated artifact/download coverage, gated legacy
  CRM/recording/termination/WhatsApp behavior, clean-image and CI work remain.
- Live Twilio/Meta/CRM/media certification, campaign soak, operational evidence,
  representative database upgrade/rollback and the intended release repository
  are not established by this patch. Process-local tickets still preclude an
  unqualified multi-replica claim.

Next bounded local work is recorded in
`../../.omx/plans/dashboard-account-next-20260905.md`; the full C01-C15 ledger is
`../../.omx/plans/finish-project-20260905.md`. No live call, CRM write, deployment,
remote change, commit or push was performed.
