# Dashboard Bug Audit — Consolidated Finish Plan

## TL;DR

> **Summary**: Complete the 6 remaining implementation tasks (13–18) and Final Verification Wave (F1–F4) of the active `dashboard-bug-audit-fix-plan.md`, picking up where 2026-06-03 execution stopped. Frontend lint/build cleanup is bundled into Task 13 because it is a hard prerequisite to that task's acceptance criteria. Task 14 is functionally ~80% done and reduced to a close-out.
>
> **Deliverables**:
> - Pre-existing frontend lint/build failures fixed (gate prerequisite)
> - `dashboard/frontend/package.json` gains a `test` script + `npm run test:e2e` (or equivalent)
> - `dashboard/backend/tests/test_task_14_backend_contract_regressions.py` confirmed passing
> - `uv run pytest dashboard/backend/tests -v --block-network` green
> - Browser walkthrough evidence for every visible dashboard page
> - Updated `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md` and `dashboard/README.md`
> - `.omo/evidence/dashboard-runtime-audit/summary.md` with full issue-to-evidence mapping
> - Issue ledger with zero `status: open` rows for in-scope `confirmed_*` issues
>
> **Effort**: Large
> **Parallel Execution**: YES — 3 execution waves + 1 final wave
> **Critical Path**: Task 13 → Task 15 → Task 18 → F1–F4 → Checkpoint C
> **Human Gate**: Checkpoint C — must wait for user "okay" before marking F1–F4 complete

---

## Context

### Original Request
The user asked to "consolidate a new plan that will cover all plans, tasks and implementations that is missing right now." This plan answers that by extracting the unfinished work from the active plan into a single, standalone, executable document.

### Source Plan and Status
- **Active plan**: `.omo/plans/dashboard-bug-audit-fix-plan.md`
  - Started 2026-06-02T20:34:52Z
  - Last activity 2026-06-03T04:55:14Z
  - 12 of 18 main tasks marked done, 6 pending (13–18), Final Wave (F1–F4) pending
  - `.omo/boulder.json` still lists 14 task_sessions as `"status": "running"` — stale, plan checkboxes are the source of truth
- **Notepads** (`.omo/notepads/dashboard-bug-audit-fix-plan/`):
  - `learnings.md` confirms tasks 1–12 are functionally complete with evidence
  - `learnings.md` 2026-06-02T22:15 entry explicitly records that **pre-existing frontend lint/build failures persist** across 11 files
  - `learnings.md` 2026-06-03T00:00 entry records Task 14 is functionally complete (37/37 focused tests pass, new test file added)
  - `decisions.md` and `problems.md` are empty — no recorded blockers from the executor

### Scope Decisions (resolved at planning time)
- **IN SCOPE**: 6 remaining implementation tasks (13–18) of the active plan + F1–F4
- **OUT OF SCOPE** (historical leftovers, intentionally not re-added):
  - `graph-canvas-config.md` (6 pending) — superseded by the active plan; archived as `graph-canvas-config-legacy` in `.omo/boulder.json`. The "GraphConfig types + 6 presets" work is now visible in `.omo/evidence/final-wave-f3-*.png` and shipped in the dashboard.
  - `rag-studio-providers-recovery.md` (12 pending) — paused 2026-05-18. The "rag-studio providers" surfaces were re-scoped into Tasks 5 and 7 of the active plan, which are now complete (per `learnings.md` 2026-06-02 entries).
- If the user wants either of these revived, that is a separate plan, not part of this one.

### Metis Review (gaps addressed)
- **Task 13 must own the frontend lint cleanup**, not Task 17. Reason: Task 13's acceptance criteria already require `npm run lint` and `npm run build` to pass. Splitting it out would create a new sub-task that is structurally redundant with Task 13's gate.
- **Task 14 is reduced to verification, not re-implementation.** The new test file and evidence logs already exist. Re-running 14 from scratch would discard 6 hours of prior work and contradict `learnings.md`.
- **Checkpoint C is non-negotiable.** Per the source plan: *"Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete. Never mark F1–F4 as checked before getting user's okay."* This plan inherits that constraint and adds an explicit acceptance criterion.
- **Frontend lint failures are a known risk, not a discovery.** `learnings.md` lists the 11 affected files. Task 13 references that list as its starting point — no audit needed.

---

## Work Objectives

### Core Objective
Restore the dashboard to honest, working runtime state by completing the audit-driven fix plan: locking the fixes with regression tests, verifying runtime behavior, and closing the issue ledger.

### Concrete Deliverables
1. Frontend `npm run lint` and `npm run build` pass (clears 11 pre-existing file failures).
2. `dashboard/frontend/package.json` has a `test` script and `test:e2e` (or Playwright wired) script.
3. Playwright E2E suite covers Core RAG, Admin governance, and New feature panels.
4. Backend `pytest dashboard/backend/tests -v --block-network` passes (full suite, not just the new Task 14 file).
5. Browser walkthrough evidence (screenshots + console + network logs) for every visible dashboard page.
6. API smoke log for canonical `/v1/*` and compatibility `/api/*` routes.
7. `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md` updated to reflect actual runtime truth.
8. `dashboard/README.md` updated with correct commands, namespace policy, and degraded-mode note.
9. `.omo/evidence/dashboard-runtime-audit/summary.md` with full issue-to-task-to-evidence mapping.
10. Issue ledger with zero in-scope `confirmed_runtime_failure` or `confirmed_static_contract_drift` rows at `status: open`.

### Definition of Done
- [x] All 6 plan tasks (13–18) marked done in the plan file.
- [x] All 4 final wave tasks (F1–F4) marked done **and** user has given explicit "okay" at Checkpoint C.
- [x] `uv run pytest dashboard/backend/tests -v --block-network` exits 0.
- [x] `cd dashboard/frontend && npm run lint` exits 0.
- [x] `cd dashboard/frontend && npm run build` exits 0.
- [x] `cd dashboard/frontend && npx playwright test` (or `npm run test:e2e`) exits 0.
- [x] `uv run pytest tests/test_docs_consistency.py -v` exits 0.
- [x] `.omo/evidence/dashboard-runtime-audit/summary.md` exists and links to all evidence paths.
- [x] Issue ledger query for `status == "open" and classification in (confirmed_runtime_failure, confirmed_static_contract_drift)` returns zero in-scope rows.

### Must Have
- One regression test per fixed issue (already true of the source plan; preserved).
- Graceful degraded behavior for missing DB/API keys/model providers.
- Canonical root `/v1/*` for new/modern dashboard APIs; `/api/*` retained only where documented compatibility requires it.
- Tenant-aware requests for tenant-scoped data.
- Audit-grade evidence under `.omo/evidence/`.
- Checkpoint C — explicit user approval before final wave closes.

### Must NOT Have (Guardrails)
- Must not skip runtime/browser evidence because unit tests pass.
- Must not invent a second canonical route namespace such as `/api/v1/*`.
- Must not require manual user verification for acceptance.
- Must not build full production orchestration for scaffold panels beyond current UI minimums.
- Must not refactor unrelated core RAG internals unless dashboard runtime directly depends on them.
- Must not store secrets in evidence logs/screenshots.
- Must not leave visible dashboard buttons as console-only no-ops.
- Must not mark an in-scope surface/action/element as deferred without explicit user approval.
- Must not add blanket `// eslint-disable` or `// type: ignore` to silence pre-existing failures.
- Must not amend or split the source plan's checkboxes from this new plan (this plan is additive).

---

## Verification Strategy

> **ZERO HUMAN INTERVENTION** for technical pass/fail. **Human approval required only at Checkpoint C** for plan closure.

- **Test Decision**: Audit-first tests-after. Backend: pytest with `--block-network`. Frontend: ESLint + Vite build + Playwright E2E. Smoke: Bash + curl + Playwright.
- **QA Policy**: Every task has agent-executed happy + degraded/no-key scenarios. Every acceptance criterion is a concrete command or assertion, never "verify it works."
- **Evidence layout**:
  - Task evidence: `.omo/evidence/task-{N}-{slug}.{ext}`
  - Audit evidence: `.omo/evidence/dashboard-runtime-audit/{api-smoke.log, browser-walkthrough.log, frontend-build.log, frontend-lint.log, backend-pytest.log, issue-ledger.json, summary.md}`
- **Network policy**: All pytest runs use `--block-network`. No live OpenAI/Jina/local-model calls in CI-style commands. Missing external keys are a degraded mode, not a failure.

---

## Execution Strategy

### Parallel Execution Waves

> **Wave 4 (3 tasks)**: 13 + 14 in parallel, then 15 sequential.
> **Wave 5 (3 tasks)**: 16 + 17 in parallel, then 18 sequential.
> **Final Wave (4 parallel reviews)**: F1 + F2 + F3 + F4 — all run in parallel; all must approve.
> **Checkpoint C** after Final Wave: present results, wait for user "okay" before marking complete.

```
Wave 4 (start immediately):
├── Task 13: Frontend tests + pre-existing lint cleanup [unspecified-high, playwright-cli]
└── Task 14: Backend contract test close-out [unspecified-high]
         ↓ (both must complete)
       Task 15: Full runtime walkthrough + API smoke [unspecified-high, playwright-cli]
         ↓

Wave 5 (after Task 15):
├── Task 16: Docs + ledger alignment [writing]
└── Task 17: Quality gates [unspecified-high]
         ↓ (both must complete)
       Task 18: Issue ledger closure + handoff [writing]
         ↓

Final Wave (after Task 18 — 4 parallel reviews):
├── F1: Plan Compliance Audit (oracle)
├── F2: Code Quality Review (unspecified-high)
├── F3: Real Manual QA (unspecified-high + playwright-cli)
└── F4: Scope Fidelity Check (deep)
         ↓
   Checkpoint C — present consolidated results → wait for user "okay"
```

### Dependency Matrix
- **Task 13** is blocked by nothing. Blocks 15, 17, 18 indirectly (Task 15's walkthrough exercises Task 13's tests).
- **Task 14** is blocked by nothing (test file already exists). Blocks 15, 17 indirectly.
- **Task 15** blocked by 13 + 14. Blocks 16, 17, 18.
- **Task 16** blocked by 15. Blocks 18.
- **Task 17** blocked by 15. Blocks 18.
- **Task 18** blocked by 16 + 17. Blocks F1–F4.
- **F1–F4** blocked by 18. Blocked by Checkpoint C.

### Critical Path
Task 13 → Task 15 → Task 18 → F1–F4 → Checkpoint C

### Agent Dispatch Summary
- **Wave 4**: 3 tasks → 2× `unspecified-high` (+ 2× `playwright-cli` for 13/15)
- **Wave 5**: 3 tasks → 1× `writing` (16), 1× `writing` (18), 1× `unspecified-high` (17)
- **Final**: 4 tasks → 1× `oracle`, 2× `unspecified-high` (+ `playwright-cli` for F3), 1× `deep`

---

## TODOs

> Implementation + Test = ONE task. Never separate.
> Every task carries: Recommended Agent Profile + Parallelization + References + Acceptance Criteria + QA Scenarios + Evidence paths.
> **FORMAT**: bare numbers (`13.`, `14.`, `15.` …) and `F1.`, `F2.`, `F3.`, `F4.` for Final Wave.

- [x] 13. Frontend regression coverage + pre-existing lint/build cleanup

  **What to do** (two phases — Phase 1 is the gate, Phase 2 is the new work):
  - **Phase 1 — Pre-existing failure cleanup** (required to make Phase 2 runnable):
    - Fix the 11 files listed in `.omo/notepads/dashboard-bug-audit-fix-plan/learnings.md` 2026-06-02T22:15 entry: `App.tsx`, `AdminModelSetup.tsx`, `ReviewQueue.tsx`, `FileUpload.tsx`, `GPUTelemetry.tsx`, `ProvidersPage.tsx`, `ConfigPanel.tsx`, `DatabaseBrowser.tsx`, `TenantContext.tsx`, `useGraphConfig.ts`, `types/index.ts`.
    - Resolve the 22 ESLint errors and 8 warnings. Address them by fixing the underlying code; do not blanket-add `eslint-disable` or expand ignores in `eslint.config.js`.
    - Resolve the 4 TypeScript build errors: `MetricsResponse`, `AdminModelSetup`, `ReviewQueue`, `GPUTelemetry` type contracts.
    - Run `cd dashboard/frontend && npm run lint` and `npm run build` to confirm both exit 0 before moving to Phase 2.
  - **Phase 2 — Test coverage**:
    - Add a `test` script and a `test:e2e` (or `playwright`) script to `dashboard/frontend/package.json`. Add `@playwright/test` to devDependencies if missing.
    - Extend `dashboard/frontend/e2e/history-replay.spec.ts` to navigate: dashboard shell, retrieval, history, providers, review queue, admin models, claims, analytics, pipeline export, wizard deploy, chat, and HTMX (if a Playwright route exists).
    - Add focused component/unit tests for `useApi.ts` URL construction (dev vs production) and 204 / empty-body handling.
    - Add a regression test asserting `resolveApiUrl('/v1/history', "https://x:8009/api", "https://x:8009/v1") === "https://x:8009/v1/history"`.
  - **Record evidence**: `.omo/evidence/task-13-frontend-lint-cleanup.log`, `.omo/evidence/task-13-frontend-build.log`, `.omo/evidence/task-13-playwright-report.txt`, `.omo/evidence/task-13-api-helper-tests.log`.

  **Must NOT do**:
  - Do not silence lint with `eslint-disable` or expand ignore config to hide the 11 failing files.
  - Do not modify `pyproject.toml` or backend code in this task.
  - Do not skip the Phase 1 cleanup; Phase 2 cannot be verified without it.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high` — Reason: front-end test architecture plus broad lint cleanup across 11 files.
  - **Skills**: [`playwright-cli`] — Required for the E2E suite.
  - **Skills evaluated but omitted**:
    - `git-master`: no commit work in this task.

  **Parallelization**:
  - Can Run In Parallel: **YES** (with Task 14)
  - Parallel Group: Wave 4
  - Blocks: Task 15 (cannot run E2E without green lint/build)
  - Blocked By: none

  **References** (executor has no interview context — be exhaustive):
  - `dashboard/frontend/package.json:6-10` — current scripts (no `test`).
  - `dashboard/frontend/package.json:18-31` — current devDependencies (no `@playwright/test`).
  - `dashboard/frontend/e2e/history-replay.spec.ts` — existing E2E pattern to extend.
  - `dashboard/frontend/src/App.tsx:41-79` — visible page registry (all pages needing smoke navigation).
  - `dashboard/frontend/src/hooks/useApi.ts:22-35` and `:255-260` — API base + fetch wrapper to test.
  - `dashboard/frontend/src/components/HistoryPanel.tsx:3-12`, `AnalyticsPanel.tsx:3-12` — direct V1 base helpers to align.
  - `.omo/notepads/dashboard-bug-audit-fix-plan/learnings.md` 2026-06-02T22:15 entry — pre-existing failure list.
  - `dashboard/frontend/eslint.config.js` — current lint configuration (must NOT be relaxed).

  **Acceptance Criteria** (agent-executable only):
  - [ ] `cd dashboard/frontend && npm run lint` exits 0.
  - [ ] `cd dashboard/frontend && npm run build` exits 0.
  - [ ] `dashboard/frontend/package.json` contains both a `test` script and a `test:e2e` (or `playwright`) script.
  - [ ] `@playwright/test` appears in `dashboard/frontend/package.json` devDependencies.
  - [ ] A unit test asserts `resolveApiUrl('/v1/history', baseApi, baseV1) === "https://<host>:8009/v1/history"` in both dev and production modes.
  - [ ] A unit test asserts that a 204 response through the shared fetch helper resolves to `null` / `undefined` without throwing.
  - [ ] `npx playwright test` (or `npm run test:e2e`) exits 0 with at least 8 spec files covering the page groups above.

  **QA Scenarios** (MANDATORY — task incomplete without these):
  ```
  Scenario: Pre-existing lint and build clean
    Tool: Bash
    Preconditions: working tree at HEAD of main, no env overrides needed
    Steps:
      1. cd dashboard/frontend && npm run lint
      2. cd dashboard/frontend && npm run build
    Expected Result: both commands exit 0; no warnings beyond the 8 previously documented
    Failure Indicators: any error mentioning the 11 listed files; any `tsc` exit code
    Evidence: .omo/evidence/task-13-frontend-lint-cleanup.log, .omo/evidence/task-13-frontend-build.log

  Scenario: API helper regression suite
    Tool: Bash
    Preconditions: Node 18+, package installed
    Steps:
      1. npm run test -- useApi
      2. Inspect generated test report for resolveApiUrl cases
    Expected Result: tests for `/v1/history` dev URL = `/v1/history`, prod URL = `https://host:8009/v1/history`; 204 response resolves to `null`
    Evidence: .omo/evidence/task-13-api-helper-tests.log

  Scenario: Repaired page smoke suite
    Tool: Playwright
    Preconditions: backend running on :8009, frontend dev server on :5173
    Steps:
      1. cd dashboard/frontend && npx playwright test
      2. Read the HTML report; assert no console errors
    Expected Result: 8+ specs pass; each visible page in App.tsx:41-79 reaches a success or deterministic degraded state
    Failure Indicators: console error, network 500, screenshot diff failure
    Evidence: .omo/evidence/task-13-playwright-report.txt
  ```

  **Evidence to Capture**:
  - [ ] `task-13-frontend-lint-cleanup.log`
  - [ ] `task-13-frontend-build.log`
  - [ ] `task-13-api-helper-tests.log`
  - [ ] `task-13-playwright-report.txt`
  - [ ] Updated `dashboard/frontend/package.json`

  **Commit**: NO | Message: `test(dashboard): cover repaired frontend flows` | Files: `dashboard/frontend/{package.json,e2e/*,src/**}`, new test files

- [x] 14. Backend contract regression tests — close-out

  **What to do** (verification only — file already exists):
  - Run the full suite: `uv run pytest dashboard/backend/tests -v --block-network` and capture output to `.omo/evidence/task-14-backend-contract-tests.log`.
  - Confirm the new file `dashboard/backend/tests/test_task_14_backend_contract_regressions.py` passes (7/7 already reported in `learnings.md` 2026-06-03T00:00 entry).
  - Run the focused no-network regression bundle: `uv run pytest dashboard/backend/tests/test_task_14_backend_contract_regressions.py dashboard/backend/tests/test_provider_config_api.py dashboard/backend/tests/test_api_contracts.py::test_v1_query_degrades_without_retrieval_dependencies dashboard/backend/tests/test_api_contracts.py::test_v1_query_stream_emits_named_terminal_sse_without_provider_network dashboard/backend/tests/test_api_contracts.py::test_v1_chat_stream_uses_canonical_sse_contract_and_no_legacy_api_route -v --block-network`. Capture to `.omo/evidence/task-14-no-network.log`. Expect 37 passed.
  - Verify no test in the new file uses `live` / `docker` / `api_key` markers.
  - Verify no test calls OpenAI, Jina, or any external URL.
  - **Do not amend the test file unless a test fails.** If a test fails, the executor must fix the smallest unit possible and re-run; do not rewrite the file.

  **Must NOT do**:
  - Do not re-implement Task 14 from scratch.
  - Do not add new tests beyond the existing file unless an issue ledger row (DASH-AUDIT-NNN) requires it.
  - Do not edit `pyproject.toml` `addopts` to skip tests that fail.
  - Do not require external API keys.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high` — Reason: full-suite verification and marker hygiene check.
  - **Skills**: `[]` — No specialized skill required.
  - **Skills evaluated but omitted**:
    - `playwright-cli`: backend pytest only.
    - `git-master`: no commit work in this task.

  **Parallelization**:
  - Can Run In Parallel: **YES** (with Task 13)
  - Parallel Group: Wave 4
  - Blocks: Task 15 (cannot smoke-test API surface without confirmed test coverage)
  - Blocked By: none

  **References**:
  - `dashboard/backend/tests/test_task_14_backend_contract_regressions.py` — the file to verify.
  - `dashboard/backend/tests/test_api_contracts.py` — canonical dashboard contract expectations.
  - `dashboard/backend/tests/test_provider_config_api.py` — provider config/readiness.
  - `dashboard/backend/tests/test_admin_models_api.py` — admin model setup.
  - `dashboard/backend/tests/test_ingestion_review_queue_api.py` — review queue.
  - `dashboard/backend/tests/test_session_state.py` — session contract.
  - `pyproject.toml:104-112` — root pytest discovery excludes `dashboard/backend/tests` unless explicit path is passed.
  - `.omo/notepads/dashboard-bug-audit-fix-plan/learnings.md` 2026-06-03T00:00 entry — prior focused run results.

  **Acceptance Criteria** (agent-executable only):
  - [ ] `uv run pytest dashboard/backend/tests -v --block-network` exits 0.
  - [ ] `dashboard/backend/tests/test_task_14_backend_contract_regressions.py` shows 7+ tests passed.
  - [ ] The focused no-network regression bundle (5 test paths) shows 37 tests passed.
  - [ ] `grep -E "(live|docker|api_key)" dashboard/backend/tests/test_task_14_backend_contract_regressions.py` returns no test-function matches.
  - [ ] `grep -E "(openai|jina|api\.openai|api\.jina)" dashboard/backend/tests/test_task_14_backend_contract_regressions.py` returns no live-provider references.
  - [ ] `.omo/evidence/task-14-backend-contract-tests.log` and `.omo/evidence/task-14-no-network.log` exist and are non-empty.

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Full dashboard backend contract suite
    Tool: Bash
    Preconditions: PostgreSQL not required; tests use fakes
    Steps:
      1. cd /mnt/nvme1tb/repos/triple-hybrid-rag
      2. uv run pytest dashboard/backend/tests -v --block-network 2>&1 | tee .omo/evidence/task-14-backend-contract-tests.log
    Expected Result: exit 0, all tests pass
    Failure Indicators: any `FAILED` line, any traceback mentioning `dashboard.backend`
    Evidence: .omo/evidence/task-14-backend-contract-tests.log

  Scenario: No external network regression
    Tool: Bash
    Preconditions: --block-network flag enabled
    Steps:
      1. uv run pytest dashboard/backend/tests/test_task_14_backend_contract_regressions.py dashboard/backend/tests/test_provider_config_api.py dashboard/backend/tests/test_api_contracts.py::test_v1_query_degrades_without_retrieval_dependencies dashboard/backend/tests/test_api_contracts.py::test_v1_query_stream_emits_named_terminal_sse_without_provider_network dashboard/backend/tests/test_api_contracts.py::test_v1_chat_stream_uses_canonical_sse_contract_and_no_legacy_api_route -v --block-network 2>&1 | tee .omo/evidence/task-14-no-network.log
    Expected Result: 37 passed
    Failure Indicators: any `RuntimeError: network call blocked` from the conftest guard
    Evidence: .omo/evidence/task-14-no-network.log
  ```

  **Evidence to Capture**:
  - [ ] `task-14-backend-contract-tests.log`
  - [ ] `task-14-no-network.log`

  **Commit**: NO | Message: `test(dashboard): cover backend runtime contracts` | Files: `dashboard/backend/tests/*`

- [x] 15. Full local runtime browser walkthrough + API smoke bundle

  **What to do** (single task, single owner):
  - **Phase A — Start stack**: `docker compose up -d` (or use existing). Start backend (`uv run python -m dashboard.backend.main` or uvicorn equivalent) on :8009. Start frontend (`cd dashboard/frontend && npm run dev`) on :5173. Both must respond healthy before Phase B.
  - **Phase B — API smoke**: For every route repaired in Tasks 2–12 of the source plan, run a curl with documented expected status + body shape. Cover at minimum: `/api/health`, `/v1/query`, `/v1/query/stream`, `/v1/history`, `/v1/llm-profiles`, `/v1/providers`, `/v1/providers/config`, `/v1/providers/readiness`, `/v1/admin/models`, `/v1/review/queue`, `/v1/review/decide`, `/v1/analytics/{monte-carlo,causal,centrality,tail-risk,regime,info-metrics,time-series,copula,game-theory}`, `/v1/pipelines/export`, `/v1/wizard/deploy`, `/v1/chat/stream`, `/htmx/search`, plus compatibility `/api/retrieve`, `/api/database/stats`. Capture to `.omo/evidence/task-15-api-smoke.log`.
  - **Phase C — Browser walkthrough**: Use Playwright to navigate every page in `dashboard/frontend/src/App.tsx:41-79`. For each page, perform one representative action. Capture: screenshot, console errors, network failures, and the resulting DOM state. Save to `.omo/evidence/task-15-walkthrough/`.
  - **Phase D — Update ledger**: For every DASH-AUDIT row, set `status` to `fixed`, `verified_not_reproducible`, or `deferred_out_of_scope`. Append a `verification_evidence` path to each row.
  - **Phase E — Run with missing external keys**: Re-run Phase B without `OPENAI_API_KEY` / `JINA_API_KEY` / any local model. Confirm provider/analytics/wizard/chat routes return deterministic degraded/not_ready states, not 500. Capture to `.omo/evidence/task-15-api-smoke-degraded.log`.

  **Must NOT do**:
  - Do not mark an issue `fixed` without an evidence file showing the runtime success.
  - Do not require user clicking; every action must be triggered by Playwright.
  - Do not start this task before Task 13 and Task 14 are both complete.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high` — Reason: end-to-end runtime orchestration and evidence collection.
  - **Skills**: [`playwright-cli`] — Required for browser walkthroughs.
  - **Skills evaluated but omitted**:
    - `git-master`: no commit work in this task.

  **Parallelization**:
  - Can Run In Parallel: **NO**
  - Parallel Group: Wave 4 (sequential, after 13 + 14)
  - Blocks: Tasks 16, 17, 18
  - Blocked By: Tasks 13, 14

  **References**:
  - `dashboard/README.md` — backend/frontend startup and SSL notes.
  - `dashboard/frontend/vite.config.ts:28-46` — dev proxy for `/api` and `/v1`.
  - `dashboard/frontend/src/App.tsx:41-79` — visible pages to walk.
  - `dashboard/backend/main.py:55-70` — FastAPI app + router registration.
  - `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` — ledger to update.
  - `dashboard/backend/tests/test_api_contracts.py` — expected response shapes per route.

  **Acceptance Criteria** (agent-executable only):
  - [ ] Backend `/api/health` returns 200; frontend renders dashboard shell on :5173.
  - [ ] `.omo/evidence/task-15-api-smoke.log` records 2xx or documented 4xx for every required route; no unhandled 500.
  - [ ] `.omo/evidence/task-15-walkthrough/` contains ≥ 1 screenshot per visible page in `App.tsx:41-79`.
  - [ ] `.omo/evidence/task-15-walkthrough/` contains a `console-errors.log` file with zero `Uncaught` entries.
  - [ ] `.omo/evidence/task-15-api-smoke-degraded.log` records degraded/not_ready responses for provider/analytics/wizard/chat when keys are absent — no 500.
  - [ ] `jq '[.issues[] | select(.status == "open" and (.classification == "confirmed_runtime_failure" or .classification == "confirmed_static_contract_drift") and .deferred_out_of_scope != true)] | length' .omo/evidence/dashboard-runtime-audit/issue-ledger.json` returns `0`.

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Full dashboard walkthrough
    Tool: Playwright
    Preconditions: backend on :8009, frontend on :5173, optional keys absent
    Steps:
      1. Start Playwright; navigate to https://localhost:5173
      2. Click through every Sidebar entry listed in App.tsx
      3. For each page, perform one representative action
      4. Save screenshot to .omo/evidence/task-15-walkthrough/{page}.png
      5. Append page name + console summary to console-errors.log
    Expected Result: every page reaches success or honest degraded state; no Uncaught exception
    Failure Indicators: screenshot blank, console Uncaught, network 500
    Evidence: .omo/evidence/task-15-walkthrough/, .omo/evidence/task-15-walkthrough/console-errors.log

  Scenario: API smoke with missing external keys
    Tool: Bash
    Preconditions: backend on :8009, OPENAI_API_KEY and JINA_API_KEY unset
    Steps:
      1. for path in /v1/providers /v1/providers/config /v1/providers/readiness /v1/llm-profiles /v1/admin/models /v1/pipelines/export /v1/wizard/deploy /v1/analytics/monte-carlo /v1/analytics/causal /v1/chat/stream; do curl -k -sS -o - -w "\n%{http_code}\n" "https://localhost:8009$path" | tee -a .omo/evidence/task-15-api-smoke-degraded.log; done
    Expected Result: each route returns documented structured response (2xx or 4xx with JSON body); no 500
    Evidence: .omo/evidence/task-15-api-smoke-degraded.log
  ```

  **Evidence to Capture**:
  - [ ] `task-15-api-smoke.log`
  - [ ] `task-15-api-smoke-degraded.log`
  - [ ] `task-15-walkthrough/` directory with per-page screenshots + `console-errors.log`
  - [ ] Updated `dashboard-runtime-audit/issue-ledger.json`

  **Commit**: NO | Message: `test(dashboard): verify runtime workflows` | Files: `.omo/evidence/*`

- [x] 16. Update docs and implementation ledger to match repaired runtime truth

  **What to do**:
  - Update `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md` to reflect the canonical `/v1/*` route matrix actually shipped in Tasks 3, 5, 7, 8, 10, 11, 12. Update the legacy `/api/*` compatibility note to list only the routes that remain.
  - Update `dashboard/README.md` to:
    - Document the correct backend/frontend start commands (uv-based, not pip).
    - Document the namespace policy: canonical root `/v1/*`; legacy `/api/*` is compatibility-only.
    - Document the degraded-mode behavior: missing `OPENAI_API_KEY` / `JINA_API_KEY` / local model returns 2xx with `status: degraded` or `not_ready`, not 500.
    - Reference `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` and `summary.md` as the canonical evidence trail.
  - Run `uv run pytest tests/test_docs_consistency.py -v` and capture to `.omo/evidence/task-16-docs-consistency.log`. Must exit 0.
  - Grep updated docs for the words "mock", "placeholder", "console" around repaired surfaces. Remaining mentions must be explicitly framed as historical / degraded / deferred. Capture to `.omo/evidence/task-16-docs-truth-audit.log`.

  **Must NOT do**:
  - Do not document aspirational features as implemented.
  - Do not edit docs outside `dashboard/README.md`, `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md`, and `tests/test_docs_consistency.py` unless an issue ledger row requires it.
  - Do not weaken the docs consistency test to make it pass.

  **Recommended Agent Profile**:
  - **Category**: `writing` — Reason: documentation and ledger alignment only.
  - **Skills**: `[]` — No specialized skill required.
  - **Skills evaluated but omitted**:
    - `playwright-cli`: this task is docs-only.

  **Parallelization**:
  - Can Run In Parallel: **YES** (with Task 17)
  - Parallel Group: Wave 5
  - Blocks: Task 18
  - Blocked By: Task 15

  **References**:
  - `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:1-12` — ledger purpose/source contract.
  - `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:154-182` — canonical `/v1/*` and `/api/*` compatibility section to update.
  - `dashboard/README.md` — dashboard startup/API documentation.
  - `tests/test_docs_consistency.py:432-443` and `:489-519` — docs consistency enforcement.
  - `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` — authoritative issue list.

  **Acceptance Criteria** (agent-executable only):
- [x] `uv run pytest tests/test_docs_consistency.py -v` exits 0.
  - [ ] `dashboard/README.md` mentions `uv run` (not `pip install`) and lists the `npm run dev` frontend command.
  - [ ] `dashboard/README.md` contains a "Route Namespace" section stating canonical `/v1/*` and compatibility `/api/*`.
  - [ ] `dashboard/README.md` contains a "Degraded Mode" section explaining missing-key behavior.
  - [ ] `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md` lists every route shipped in Tasks 3, 5, 7, 8, 10, 11, 12 as `implemented` or `implemented-gated` (not `scaffold` or `absent`).
  - [ ] `.omo/evidence/task-16-docs-truth-audit.log` records zero hits for "mock"/"placeholder"/"console" in the context of repaired surfaces, OR records explicit "historical" framing for any remaining hits.

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Documentation consistency
    Tool: Bash
    Preconditions: working tree at HEAD
    Steps:
      1. uv run pytest tests/test_docs_consistency.py -v 2>&1 | tee .omo/evidence/task-16-docs-consistency.log
    Expected Result: exit 0; no FAIL line
    Failure Indicators: any test that mentions WEB_SERVER_IMPLEMENTATION_LEDGER or dashboard/README failing
    Evidence: .omo/evidence/task-16-docs-consistency.log

  Scenario: No aspirational docs regression
    Tool: Bash
    Steps:
      1. grep -nE "mock|placeholder|console" dashboard/README.md docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md | tee .omo/evidence/task-16-docs-truth-audit.log
      2. Inspect hits; for each, confirm context is historical / degraded / deferred
    Expected Result: zero hits OR every hit is explicitly framed as historical/degraded/deferred
    Evidence: .omo/evidence/task-16-docs-truth-audit.log
  ```

  **Evidence to Capture**:
  - [ ] Updated `dashboard/README.md`
  - [ ] Updated `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md`
  - [ ] `task-16-docs-consistency.log`
  - [ ] `task-16-docs-truth-audit.log`

  **Commit**: NO | Message: `docs(dashboard): align runtime contract docs` | Files: `dashboard/README.md`, `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md`, possibly `tests/test_docs_consistency.py`

- [x] 17. Run quality gates and fix dashboard-only lint/type/build fallout

  **What to do**:
  - Run all six quality gates and capture output:
    - `uv run ruff check src/ tests/ dashboard/backend` → `.omo/evidence/task-17-ruff.log`
    - `uv run mypy src/` → `.omo/evidence/task-17-mypy.log`
    - `uv run pytest dashboard/backend/tests -v --block-network` → `.omo/evidence/task-17-backend-pytest.log`
    - `cd dashboard/frontend && npm run lint` → `.omo/evidence/task-17-frontend-lint.log`
    - `cd dashboard/frontend && npm run build` → `.omo/evidence/task-17-frontend-build.log`
    - `cd dashboard/frontend && npx playwright test` (or `npm run test:e2e`) → `.omo/evidence/task-17-playwright.log`
  - If any gate fails because of dashboard-related code (anything under `dashboard/` or modules touched by Tasks 2–16 of the source plan), fix the smallest unit. Do not refactor unrelated code.
  - If a gate fails for **pre-existing, non-dashboard reasons** (e.g., a `src/triple_hybrid_rag/...` module unrelated to dashboard), record the failure in `.omo/evidence/task-17-pre-existing-failures.log` with `path:line` and the gate command. Do not fix it.
  - Inspect git status / diff after the gates. Confirm no new blanket ignores, broad test skips, or disabled checks were added. Capture to `.omo/evidence/task-17-no-broad-ignores.log`.

  **Must NOT do**:
  - Do not silence errors with `eslint-disable`, `# type: ignore`, `# noqa`, or `--ignore` flags added to silence dashboard issues.
  - Do not modify `pyproject.toml` `addopts` to skip dashboard tests.
  - Do not refactor `src/triple_hybrid_rag/` modules that are not part of the dashboard plan scope.
  - Do not mark this task done with any of the six gates failing for dashboard reasons.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high` — Reason: cross-stack quality gate debugging.
  - **Skills**: `[]` — No specialized skill required.
  - **Skills evaluated but omitted**:
    - `playwright-cli`: the Playwright run is delegated to a pre-existing test, not an interactive run.
    - `git-master`: no commit work in this task.

  **Parallelization**:
  - Can Run In Parallel: **YES** (with Task 16)
  - Parallel Group: Wave 5
  - Blocks: Task 18
  - Blocked By: Task 15

  **References**:
  - `pyproject.toml:104-126` — pytest, ruff, mypy config.
  - `dashboard/frontend/package.json:6-10` — frontend lint/build scripts.
  - `AGENTS.md` — repo commands and `uv` package-manager rule.
  - `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` — for classifying dashboard vs non-dashboard failures.

  **Acceptance Criteria** (agent-executable only):
  - [ ] `uv run ruff check src/ tests/ dashboard/backend` exits 0.
  - [ ] `uv run mypy src/` exits 0 OR any failure is recorded in `task-17-pre-existing-failures.log` with `path:line`.
  - [ ] `uv run pytest dashboard/backend/tests -v --block-network` exits 0.
  - [ ] `cd dashboard/frontend && npm run lint` exits 0.
  - [ ] `cd dashboard/frontend && npm run build` exits 0.
- [x] `cd dashboard/frontend && npx playwright test` (or `npm run test:e2e`) exits 0.
  - [ ] `git diff` shows no new entries in `dashboard/frontend/eslint.config.js` ignore lists, no new `--ignore` flags in `pyproject.toml`, no new `eslint-disable` comments.

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Full quality gate bundle
    Tool: Bash
    Preconditions: clean working tree
    Steps:
      1. uv run ruff check src/ tests/ dashboard/backend 2>&1 | tee .omo/evidence/task-17-ruff.log
      2. uv run mypy src/ 2>&1 | tee .omo/evidence/task-17-mypy.log
      3. uv run pytest dashboard/backend/tests -v --block-network 2>&1 | tee .omo/evidence/task-17-backend-pytest.log
      4. (cd dashboard/frontend && npm run lint) 2>&1 | tee .omo/evidence/task-17-frontend-lint.log
      5. (cd dashboard/frontend && npm run build) 2>&1 | tee .omo/evidence/task-17-frontend-build.log
      6. (cd dashboard/frontend && npx playwright test) 2>&1 | tee .omo/evidence/task-17-playwright.log
    Expected Result: all six commands exit 0
    Failure Indicators: any non-zero exit code from steps 1–6
    Evidence: .omo/evidence/task-17-{ruff,mypy,backend-pytest,frontend-lint,frontend-build,playwright}.log

  Scenario: No broad ignore regression
    Tool: Bash
    Preconditions: working tree shows only the changes from Tasks 13–17
    Steps:
      1. git diff --unified=0 -- dashboard/frontend/eslint.config.js | tee .omo/evidence/task-17-no-broad-ignores.log
      2. git diff --unified=0 -- pyproject.toml | tee -a .omo/evidence/task-17-no-broad-ignores.log
      3. Inspect diffs for new `ignorePatterns` entries, new `--ignore=` flags, or new `disable` rules
    Expected Result: zero new ignores added
    Evidence: .omo/evidence/task-17-no-broad-ignores.log
  ```

  **Evidence to Capture**:
  - [ ] `task-17-ruff.log`
  - [ ] `task-17-mypy.log`
  - [ ] `task-17-backend-pytest.log`
  - [ ] `task-17-frontend-lint.log`
  - [ ] `task-17-frontend-build.log`
  - [ ] `task-17-playwright.log`
  - [ ] `task-17-no-broad-ignores.log`
  - [ ] `task-17-pre-existing-failures.log` (if any)

  **Commit**: NO | Message: `chore(dashboard): pass runtime quality gates` | Files: dashboard and quality-gate-fixing files only

- [x] 18. Consolidate issue ledger closure and prepare execution handoff

  **What to do**:
  - Produce `.omo/evidence/dashboard-runtime-audit/summary.md` with the following sections:
    1. **Issue distribution** — total issues by classification × severity × status, derived from `.omo/evidence/dashboard-runtime-audit/issue-ledger.json`.
    2. **Issue-to-task mapping** — for every `status: fixed` issue, list: `issue_id`, the source-plan task that fixed it (1–12), the regression test path, and the evidence file.
    3. **Deferral rationale** — for every `deferred_out_of_scope` row, list: `issue_id`, `user_approved_deferral: true`, approval timestamp, and rationale. (If no deferrals exist, state "no deferrals".)
    4. **Evidence index** — list every `.omo/evidence/task-{N}-*` and `.omo/evidence/dashboard-runtime-audit/*` file with a one-line description.
    5. **Quality-gate summary** — copy the exit codes from the six logs in Task 17.
    6. **Outstanding risks** — any pre-existing failures in `task-17-pre-existing-failures.log`.
  - Run a small validation: `jq '[.issues[] | select(.status == "open" and (.classification == "confirmed_runtime_failure" or .classification == "confirmed_static_contract_drift") and .deferred_out_of_scope != true)] | length' .omo/evidence/dashboard-runtime-audit/issue-ledger.json` must return `0`. Capture to `.omo/evidence/task-18-ledger-closure.log`.
  - Run a small validation: every `status: fixed` row must reference at least one existing evidence file. Capture to `.omo/evidence/task-18-evidence-completeness.log`.
  - Do **not** mark Final Verification tasks complete. They are owned by the Final Wave review agents and the user.

  **Must NOT do**:
  - Do not hide unresolved issues. If a `confirmed_*` row remains `open` at the end of Tasks 13–17, document it in `summary.md` and call it out — do not silently move it to `deferred`.
  - Do not mark F1–F4 done; those are owned by the Final Wave.
  - Do not commit or amend the source plan's checkboxes from this task.

  **Recommended Agent Profile**:
  - **Category**: `writing` — Reason: evidence consolidation and execution handoff only.
  - **Skills**: `[]` — No specialized skill required.
  - **Skills evaluated but omitted**:
    - `git-master`: no commit work in this task.
    - `playwright-cli`: no browser interaction needed.

  **Parallelization**:
  - Can Run In Parallel: **NO**
  - Parallel Group: Wave 5 (sequential, after 16 + 17)
  - Blocks: F1, F2, F3, F4
  - Blocked By: Tasks 16, 17

  **References**:
  - `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` — authoritative issue inventory.
  - `.omo/evidence/dashboard-runtime-audit/` — evidence root for logs/screenshots/traces.
  - `.omo/plans/dashboard-bug-audit-fix-plan.md` Tasks 1–17 — required mapping from issue to fix/test/evidence.
  - `.omo/notepads/dashboard-bug-audit-fix-plan/learnings.md` — task-by-task summary of what was repaired.
  - `dashboard/README.md`, `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md` — updated by Task 16.

  **Acceptance Criteria** (agent-executable only):
  - [ ] `.omo/evidence/dashboard-runtime-audit/summary.md` exists and is non-empty.
  - [ ] `summary.md` contains all six required sections.
  - [ ] `jq '[.issues[] | select(.status == "open" and (.classification == "confirmed_runtime_failure" or .classification == "confirmed_static_contract_drift") and .deferred_out_of_scope != true)] | length' .omo/evidence/dashboard-runtime-audit/issue-ledger.json` returns `0`.
  - [ ] Every `status: fixed` row in the ledger references a file that exists under `.omo/evidence/`.
  - [ ] Every `deferred_out_of_scope` row (if any) has `user_approved_deferral: true` and a recorded approval summary.
  - [ ] `summary.md` links to every `.omo/evidence/task-{N}-*` file produced by Tasks 13–17.
  - [ ] `summary.md` includes a "Quality-Gate Summary" section with the exit codes from the six Task 17 logs.

  **QA Scenarios** (MANDATORY):
  ```
  Scenario: Issue ledger closure audit
    Tool: Bash
    Preconditions: Tasks 13–17 complete
    Steps:
      1. jq '[.issues[] | select(.status == "open" and (.classification == "confirmed_runtime_failure" or .classification == "confirmed_static_contract_drift") and .deferred_out_of_scope != true)] | length' .omo/evidence/dashboard-runtime-audit/issue-ledger.json | tee .omo/evidence/task-18-ledger-closure.log
    Expected Result: 0
    Failure Indicators: any positive number
    Evidence: .omo/evidence/task-18-ledger-closure.log

  Scenario: Evidence completeness audit
    Tool: Bash
    Preconditions: summary.md written
    Steps:
      1. jq -r '.issues[] | select(.status == "fixed") | .verification_evidence // empty' .omo/evidence/dashboard-runtime-audit/issue-ledger.json > /tmp/fixed-paths.txt
      2. for p in $(cat /tmp/fixed-paths.txt); do test -e "$p" || echo "MISSING: $p"; done | tee .omo/evidence/task-18-evidence-completeness.log
    Expected Result: zero MISSING lines
    Evidence: .omo/evidence/task-18-evidence-completeness.log
  ```

  **Evidence to Capture**:
  - [ ] `dashboard-runtime-audit/summary.md`
  - [ ] `task-18-ledger-closure.log`
  - [ ] `task-18-evidence-completeness.log`

  **Commit**: NO | Message: `n/a` | Files: `.omo/evidence/dashboard-runtime-audit/summary.md`

---

## Final Verification Wave (MANDATORY — after ALL implementation tasks)

> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results and get explicit user "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1–F4 as checked before getting user's okay.**

- [x] F1. **Plan Compliance Audit** — `oracle`
  For every `Must Have` in this plan: read the file or run the command, verify it exists and meets the criterion. For every `Must NOT Have`: search the codebase for the forbidden pattern. Cross-check evidence files exist. Read the issue ledger and confirm no in-scope `confirmed_*` rows are `open`. Output: `Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT: APPROVE/REJECT`.
- [x] F2. **Code Quality Review** — `unspecified-high`
  Run `uv run ruff check src/ tests/ dashboard/backend`, `cd dashboard/frontend && npm run lint`, `cd dashboard/frontend && npm run build`, `uv run pytest dashboard/backend/tests -v --block-network`. Inspect diff: no new `as any`, `@ts-ignore`, `eslint-disable`, broad ignores, commented-out code, console.log in prod, unused imports. Check for AI slop: excessive comments, over-abstraction, generic names. Output: `Lint [PASS/FAIL] | Build [PASS/FAIL] | Tests [N pass/N fail] | Files [N clean/N issues] | VERDICT`.
- [x] F3. **Real Manual QA** — `unspecified-high` (+ `playwright-cli`)
  Start backend + frontend from clean state. Walk every visible page in `dashboard/frontend/src/App.tsx:41-79` via Playwright. Capture screenshots. Trigger one canonical action per page (query, history replay, provider delete, review decide, admin validate/save, claim evidence, analytics, pipeline export, wizard deploy, chat, HTMX). Assert no console errors, no uncaught exceptions, deterministic degraded states for missing keys. Save to `.omo/evidence/final-qa/`. Output: `Scenarios [N/N pass] | Integration [N/N] | Edge Cases [N tested] | VERDICT`.
- [x] F4. **Scope Fidelity Check** — `deep`
  For each task 13–18: read `What to do` and the actual diff. Verify 1:1 — everything specified was built; nothing beyond spec was built. Check `Must NOT do` compliance. Detect cross-task contamination (Task N touching Task M's files outside the agreed scope). Flag unaccounted changes. Output: `Tasks [N/N compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`.

---

## Commit Strategy

- Do not commit automatically. The user did not request commits.
- If the user later asks for commits: one cohesive commit after Final Verification approval — `fix(dashboard): restore runtime dashboard workflows`.
- Never commit secrets, generated cert keys, `.env`, or large Playwright traces.

---

## Success Criteria

- [x] Tasks 13–18 all marked done in this plan.
- [x] F1–F4 all marked done **and** user has given explicit "okay" at Checkpoint C.
- [x] All Definition of Done items checked.
- [x] `.omo/evidence/dashboard-runtime-audit/summary.md` exists with all evidence paths.
- [x] Issue ledger has zero in-scope `confirmed_*` rows at `status: open`.

---

## Out of Scope (explicitly excluded)

- `graph-canvas-config.md` (6 pending) — superseded, archived as legacy in boulder.json.
- `rag-studio-providers-recovery.md` (12 pending) — paused, surfaces re-scoped into active plan Tasks 5/7 (now complete).
- Dashboard feature additions beyond the visible page set in `App.tsx:41-79`.
- Core RAG internals refactor (out of scope per the source plan's `Must NOT Have`).
- Migration policy changes (consult `docs/DATABASE_MIGRATIONS.md` separately).
