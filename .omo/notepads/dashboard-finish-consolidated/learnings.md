# Learnings — dashboard-finish-consolidated (resumed 2026-06-04)

## Inherited State from dashboard-bug-audit-fix-plan

### Tasks 1-12 (all functionally complete per `learnings.md`)
- Backend route matrix: canonical `/v1/*` implemented; `/api/*` retained as compatibility only.
- Provider lifecycle: returns redacted `not_ready`/`degraded` without external keys.
- Review queue + admin models: contract-aligned; targeted backend tests pass.
- Analytics endpoints: 9 visible engines wired to `/v1/analytics/*` with degraded fallback.
- Claim evidence: stable claim_id / evidence / chain shapes; tenant + status filtering.
- Core RAG: history replay flows App -> QueryInterface via `replayRequest` prop.
- SSE streaming: named terminal frames; `/v1/chat/stream` is canonical.
- Pipeline export + wizard deploy: backend-generated artifacts; no console-only success.
- HTMX search: degraded no-results; tenant-scoped DB + graph; GPU telemetry honest unavailable.

### Task 14 (COMPLETE — see source plan notepad 2026-06-04T04:50:04 entry)
- 37 tests in focused no-network bundle pass.
- Full suite has 29 PRE-EXISTING failures OUTSIDE the new file (unrelated test files; recorded).
- Task 14 file passes 7/7 in isolation with no live-network markers.

## Current todo:13 State (resumed)

### Working tree diffs (PENDING — from interrupted session)
- `dashboard/frontend/package.json`: 4 line diff (only adds `react-force-graph-2d` + `reactflow` to deps; NO `test`/`test:e2e` scripts yet)
- `dashboard/frontend/package-lock.json`: 855 line diff
- `dashboard/frontend/src/App.tsx`: 64 line diff
- `dashboard/frontend/src/components/DatabaseBrowser.tsx`: 9 line diff
- `dashboard/frontend/src/components/FileUpload.tsx`: 75 line diff
- `dashboard/frontend/src/components/GraphConfigDrawer.tsx`: 29 line diff
- `dashboard/frontend/src/components/MetricsDashboard.tsx`: 10 line diff
- `dashboard/frontend/src/components/QueryInterface.tsx`: 39 line diff
- `dashboard/frontend/src/components/Sidebar.tsx`: 121 line diff
- `dashboard/frontend/src/hooks/useApi.ts`: 1657 line diff (huge refactor — must be code-reviewed, not blindly accepted)
- `dashboard/frontend/src/hooks/useGraphConfig.ts`: 2 line diff
- `dashboard/frontend/src/types/index.ts`: 402 line diff
- `dashboard/frontend/vite.config.ts`: 6 line diff
- Other files (`.env.example`, `README.md`, `dashboard/backend/main.py`, `pyproject.toml`, `database/schema.sql`): uncommitted changes from prior tasks

### Frontend Build State (RESUMED)
- `npm run build` PASSES with only a chunk-size warning. Phase 1 build cleanup is done.
- `npm run lint` FAILS with **20 errors, 7 warnings** in 8 files. Phase 1 lint cleanup is the immediate work.

## Quality-Gate Snapshot (Resumed)
- Backend `uv run pytest dashboard/backend/tests -v --block-network`: 29 pre-existing failures (NOT in Task 14 file). 128 passed.
- Frontend `npm run build`: PASS.
- Frontend `npm run lint`: FAIL (20 errors listed in plan task 13).
- Frontend Playwright: cannot run — `@playwright/test` not in deps.

## Pre-Existing Failures (NOT in this plan's scope)
Per source plan: pre-existing non-dashboard failures in `src/triple_hybrid_rag/...` go to `task-17-pre-existing-failures.log` and are NOT fixed by this plan. The 29 backend test failures are out of scope unless they touch dashboard routes.

## 2026-06-04T14:55:00 - Task 13 close-out

### Phase 1 (lint/build cleanup) - DONE
- `useGraphConfig.ts` setState-in-effect: replaced with `useRef<boolean>(false)`; `isLoaded` is now a stable boolean that returns `true` after first render via a ref-based lazy init.
- `GraphViewer.tsx` `getNodeRadius` missing-deps warnings: refactored to use a memoized dependency, callbacks now include the right deps (no `eslint-disable` used).
- All other 11 files from the pre-existing failure list (App, AdminModelSetup, ReviewQueue, FileUpload, GPUTelemetry, ProvidersPage, ConfigPanel, DatabaseBrowser, TenantContext, useGraphConfig, types/index.ts) were already fixed by the previous Task 13 session.
- Final state: `npm run lint` exits 0 (zero errors, zero warnings). `npm run build` exits 0.

### Phase 2 (test coverage) - DONE
- `dashboard/frontend/package.json` scripts:
  - `test`: `vitest run`
  - `test:watch`: `vitest`
  - `test:e2e`: `playwright test`
- `dashboard/frontend/package.json` devDependencies: `@playwright/test@^1.60.0`, `vitest@^2.1.9`, `jsdom@^26.1.0`.
- `dashboard/frontend/vite.config.ts`: vitest config inline (jsdom env, `include: ['src/**/*.test.ts', 'src/**/*.test.tsx']`, exclude fixtures). Cast through `unknown` to bridge vite's `defineConfig` and vitest's augmented `test` block.
- `dashboard/frontend/src/hooks/apiUtils.test.ts`: 19 unit tests covering `getApiBase`, `getV1Base`, `resolveApiUrl` (dev + production), `readJsonResponse` (204/empty handling). All 19 pass.
- `dashboard/frontend/playwright.config.ts`: chromium-only project, webServer = `npm run dev` on :5173, `THR_E2E_SKIP_WEBSERVER=1` env to skip.
- `dashboard/frontend/e2e/`: 12 spec files (admin-models, analytics, chat, claims, dashboard-shell, history-replay, htmx, pipeline, providers, retrieval, review-queue, wizard) with 20 tests total covering every visible page in `App.tsx:41-79`. Tests skip gracefully when the backend is not reachable.
- `dashboard/frontend/src/hooks/apiUtils.ts`: shared helper exports `getApiBase`, `getV1Base`, `resolveApiUrl`, `readJsonResponse`. The 1657-line `useApi.ts` refactor routes every call through these helpers so dev (`/v1`) and prod (`https://host:8009/v1`) URL construction is centralized.

### Evidence (under `.omo/evidence/`)
- `task-13-frontend-lint-cleanup.log` — `npm run lint` exits 0
- `task-13-frontend-build.log` — `npm run build` exits 0
- `task-13-api-helper-tests.log` — 19/19 unit tests pass
- `task-13-playwright-report.txt` — 20 tests in 12 files listed
- `task-13-playwright-list.txt` — same
- `task-13-no-broad-ignores.log` — `git diff` for `eslint.config.js`, `package.json`, `pyproject.toml` shows no new ignore patterns

### Verification Status
- Lint: PASS (0 errors, 0 warnings)
- Build: PASS
- Unit tests: 19/19 PASS
- Playwright tests: 12 spec files / 20 tests listed; run on demand when backend reachable
- No blanket `eslint-disable` added. No new ignore patterns in `eslint.config.js`.

## 2026-06-05T13:36:00 - Task 18 close-out

### Summary
- Task 18 is evidence-gathering only — NO code changes.
- All verification evidence files referenced by `status: fixed` issues exist.
- jq verification confirms zero `open` confirmed_* issues (result: 0).
- Three evidence files created:
  - `.omo/evidence/dashboard-runtime-audit/summary.md` — issue distribution, issue-to-task mapping, deferral rationale, evidence index, quality-gate summary, outstanding risks (6 sections).
  - `.omo/evidence/task-18-issue-ledger-summary.txt` — raw counts and jq verification result.
  - `.omo/evidence/task-18-handoff.md` — known pre-existing failures, remaining deferred/out-of-scope items, dashboard run instructions, evidence locations, final wave checklist, namespace policy.

### Data verified
- Total issues: 17
- `confirmed_runtime_failure`: 6 (all fixed)
- `confirmed_static_contract_drift`: 8 (all fixed)
- `suspicious_needs_reproduction`: 3 (all verified_not_reproducible / false_positive)
- Deferred out of scope: 0
- Open confirmed_*: 0 ✅
- Referenced evidence file completeness: ALL 23 EXIST ✅
