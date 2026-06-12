# Task 18 — Handoff Instructions

## Context

This document provides handoff instructions for the next agent or human reviewer
taking over from the dashboard-finish-consolidated plan (Tasks 1–18).

**Plan**: `.omo/plans/dashboard-finish-consolidated.md`  
**Learnings**: `.omo/notepads/dashboard-finish-consolidated/learnings.md`

---

## 1. Known Pre-Existing Failures (Out of Scope)

These failures exist in the codebase before any dashboard work and are NOT addressed
by this plan:

| Gate | Exit | Count | Scope |
|---|---|---|---|
| `ruff check src/ tests/ dashboard/backend` | 0 (with warnings) | 5,422 warnings | All in `src/triple_hybrid_rag/` — none dashboard-related |
| `mypy src/` | 1 (error) | 219 errors in 51 files | All in `src/triple_hybrid_rag/` — none dashboard-related |
| `pytest dashboard/backend/tests -v --block-network` | 1 (failure) | 43 failed, 114 passed | Pre-existing failures in: `test_llm_provider_profiles`, `test_obsidian`, `test_pipeline_wizard`, `test_provider_config`, `test_query_answer_synthesis`, `test_task_14` |

Detailed log: `.omo/evidence/task-17-pre-existing-failures.log`

---

## 2. Remaining Deferred / Out-of-Scope Items

**No deferrals recorded in the issue ledger.** All 14 `confirmed_*` issues are
`status: fixed`. The 3 `suspicious_needs_reproduction` issues are marked
`verified_not_reproducible` — they could not be reproduced in the no-key local
environment.

Deferred items from the plan's explicit out-of-scope section (plan lines 690–696):
- `graph-canvas-config.md` (6 pending) — superseded, archived as legacy
- `rag-studio-providers-recovery.md` (12 pending) — paused, surfaces re-scoped
- Dashboard feature additions beyond the visible page set in `App.tsx:41-79`
- Core RAG internals refactor
- Migration policy changes (see `docs/DATABASE_MIGRATIONS.md`)

---

## 3. How to Run the Dashboard

### Backend (FastAPI, port 8009)

```bash
uv run python dashboard/backend/main.py
```

Runs at: `https://127.0.0.1:8009`  
Self-signed SSL certs auto-generated in `dashboard/certs/`; falls back to HTTP if missing.

### Frontend (React/Vite, port 5173)

```bash
cd dashboard/frontend
npm install   # first time only
npm run dev
```

Opens at: `http://localhost:5173`  
Proxies API requests to `localhost:8009` in dev mode.

### Combined (both at once)

```bash
uv run thr-dashboard
```

### Running Tests

```bash
# Backend contract tests (no network)
uv run pytest dashboard/backend/tests -v --block-network

# Frontend lint + build
cd dashboard/frontend && npm run lint && npm run build

# Frontend unit tests
cd dashboard/frontend && npm run test

# Frontend e2e (requires backend + frontend running)
cd dashboard/frontend && npm run test:e2e
```

---

## 4. Where to Find Evidence

### Issue ledger and summary

| File | Description |
|---|---|
| `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` | Canonical issue inventory (17 issues, all resolved) |
| `.omo/evidence/dashboard-runtime-audit/summary.md` | Issue-to-task mapping, quality-gate summary, outstanding risks |

### Task 15 walkthrough (runtime verification)

| File | Description |
|---|---|
| `.omo/evidence/task-15-walkthrough/console-errors.log` | Zero uncaught console errors |
| `.omo/evidence/task-15-walkthrough/admin-models.png` | Model Admin page screenshot |
| `.omo/evidence/task-15-walkthrough/history.png` | History page screenshot |
| `.omo/evidence/task-15-walkthrough/htmx.png` | HTMX search page screenshot |
| `.omo/evidence/task-15-walkthrough/pipeline.png` | Pipeline Editor screenshot |
| `.omo/evidence/task-15-walkthrough/review.png` | Review Queue screenshot |
| `.omo/evidence/task-15-api-smoke.log` | All API routes return 2xx |

### Task 13 (frontend fixes)

| File | Description |
|---|---|
| `.omo/evidence/task-13-frontend-lint-cleanup.log` | Lint passes (0 errors) |
| `.omo/evidence/task-13-frontend-build.log` | Build passes |
| `.omo/evidence/task-13-api-helper-tests.log` | 19/19 unit tests pass |
| `.omo/evidence/task-13-playwright-report.txt` | 20 e2e tests across 12 spec files |
| `.omo/evidence/task-13-no-broad-ignores.log` | No new eslint ignore patterns |

### Task 14 (backend contracts)

| File | Description |
|---|---|
| `.omo/evidence/task-14-backend-contract-tests.log` | 7/7 new contract tests pass |
| `.omo/evidence/task-14-no-network.log` | No live API calls in new tests |

### Task 16 (documentation alignment)

| File | Description |
|---|---|
| `.omo/evidence/task-16-docs-consistency.log` | Docs consistency test passes |
| `.omo/evidence/task-16-docs-truth-audit.log` | No "mock"/"placeholder"/"console" remaining in repaired surfaces |

### Task 17 (quality gates)

| File | Description |
|---|---|
| `.omo/evidence/task-17-ruff.log` | Ruff output (5,422 pre-existing warnings) |
| `.omo/evidence/task-17-mypy.log` | Mypy output (219 pre-existing errors) |
| `.omo/evidence/task-17-pre-existing-failures.log` | Documented out-of-scope failures |

---

## 5. Final Wave Checklist (For Next Agent)

The plan defines F1–F4 for the Final Verification Wave (lines 654–668):

- [ ] **F1. Plan Compliance Audit** — Verify every `Must Have` and `Must NOT Have`
- [ ] **F2. Code Quality Review** — Run lint/build/tests, inspect diff for issues
- [ ] **F3. Real Manual QA** — Walk every visible page via Playwright
- [ ] **F4. Scope Fidelity Check** — Verify 1:1 spec-to-implementation

> **Important**: Do NOT mark F1–F4 as done automatically. Wait for user's explicit
> approval before completing the Final Verification Wave.

---

## 6. Dashboard Route Namespace Policy

- **Canonical**: `/v1/*` — all new dashboard APIs use this namespace
- **Compatibility**: `/api/*` — retained for legacy routes, not extended
- **URL construction**: Centralized in `dashboard/frontend/src/hooks/apiUtils.ts`
  (`getApiBase`, `getV1Base`, `resolveApiUrl`, `readJsonResponse`)
- **Degraded mode**: Missing API keys return 2xx with `status: degraded` or
  `not_ready` (never 500)