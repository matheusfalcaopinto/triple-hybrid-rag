# Dashboard Runtime Rescue: Audit and Fix Plan

## TL;DR
> **Summary**: Build a complete issue inventory for the dashboard, then repair the frontend/backend contract drift, missing endpoints, prototype surfaces, tenant/session gaps, and runtime QA coverage that make features fail despite passing unit tests.
> **Deliverables**:
> - Evidence-backed dashboard issue ledger under `.omo/evidence/dashboard-runtime-audit/`
> - Working canonical `/v1/*` API surfaces with required legacy `/api/*` compatibility
> - Working Core RAG, Admin governance, and New feature panel workflows
> - Regression tests and browser/API evidence for every repaired surface
> **Effort**: XL
> **Parallel**: YES - 5 waves
> **Critical Path**: Task 1 → Tasks 2-5 → Tasks 6-15 → Tasks 16-18 → Final Verification Wave

## Context
### Original Request
The user reported that the previous session added many features and unit tests pass, but the dashboard and the features themselves mostly do not work. This session must identify all dashboard issues, bugs, and errors together, then plan the fix for each problem found.

### Interview Summary
- Treat as architecture-level runtime rescue, not a single bugfix.
- Make currently visible prototype/scaffold surfaces working now: HTMX mock search, Wizard deploy, Pipeline export, and Analytics endpoints.
- Require full local runtime verification: Docker services, backend, frontend, browser walkthroughs, API smoke tests, and evidence captures.
- Prioritize all major workflow groups: Core RAG flow, Admin governance, and New feature panels.
- If external API keys/heavy local models are missing, require graceful degradation with clear unavailable states and deterministic mocked/local smoke paths.
- Test strategy: audit-first tests-after. Reproduce and inventory each issue, fix it, then add backend/frontend/E2E regression coverage.

### Metis Review (gaps addressed)
- Define a confirmed issue taxonomy before fixes: `confirmed_runtime_failure`, `confirmed_static_contract_drift`, `suspicious_needs_reproduction`, `deferred_out_of_scope`.
- Standardize canonical API namespace on root `/v1/*`; preserve legacy `/api/*` only as documented compatibility for current dashboard flows.
- Do not expand scaffold surfaces into full products: implement deterministic minimum runtime behavior for current UI only.
- Do not require external API keys for smoke success; every priority workflow needs mocked/local/degraded verification.
- Store audit evidence under `.omo/evidence/dashboard-runtime-audit/` and task evidence under `.omo/evidence/task-{N}-{slug}.*`.

## Work Objectives
### Core Objective
Make the dashboard truthful and operational by reconciling frontend pages, backend routes, data schemas, tenant/session behavior, and runtime verification with the intended canonical contracts.

### Deliverables
- Runtime/static issue ledger with reproduction steps and evidence for every discovered issue.
- Fixed API client base routing and JSON/204 handling.
- Fixed canonical `/v1/*` routes and compatibility `/api/*` behavior used by the dashboard.
- Working retrieval, ingestion, provider profile, history replay, session, review queue, claim evidence, admin model setup, chat/SSE, analytics, wizard deploy, pipeline export, GPU telemetry, graph/database, and HTMX workflows.
- Regression tests covering repaired backend contracts, frontend behavior, and Playwright browser walkthroughs.

### Definition of Done (verifiable conditions with commands)
- `docker compose up -d` starts required infrastructure, or failures are captured with degraded-mode evidence.
- `uv run pytest dashboard/backend/tests -v --block-network` passes.
- `uv run pytest tests/test_docs_consistency.py -v` passes.
- `uv run ruff check src/ tests/ dashboard/backend` passes.
- `uv run mypy src/` passes or pre-existing non-dashboard findings are documented in `.omo/evidence/dashboard-runtime-audit/mypy.log`.
- From `dashboard/frontend`: `npm run lint` passes.
- From `dashboard/frontend`: `npm run build` passes.
- From `dashboard/frontend`: `npx playwright test` passes if Playwright is available; otherwise executor adds the missing declared test dependency as part of the frontend test task and re-runs.
- Backend smoke checks return expected status/body shapes for `/api/health`, `/v1/query`, `/v1/query/stream`, `/v1/history`, `/v1/llm-profiles`, `/v1/providers`, `/v1/providers/config`, `/v1/providers/readiness`, `/v1/admin/models`, `/v1/review/queue`, `/v1/analytics/*`, `/v1/pipelines/export`, `/v1/wizard/deploy`, `/htmx/search`.
- Playwright walkthrough captures screenshots/traces for Core RAG, Admin governance, and New feature panel workflows.

### Must Have
- Audit phase before implementation fixes.
- One issue ledger row per problem with: `id`, `surface`, `severity`, `classification`, `static_evidence`, `runtime_evidence`, `reproduction_command`, `expected`, `actual`, `fix_area`, `regression_test`, `status`.
- Human-in-the-loop scope-control checkpoints that pause for user review after the initial issue ledger, before accepting any deferred issue, and after final verification results.
- Every fixed issue gets at least one regression check.
- Graceful degraded behavior for missing DB/API keys/model providers: no normal dashboard route may 500 solely because optional external credentials are absent.
- Canonical root `/v1/*` for new/modern dashboard APIs; `/api/*` retained only where documented compatibility requires it.
- Tenant-aware requests for data that is tenant-scoped.

### Must NOT Have (guardrails, AI slop patterns, scope boundaries)
- Must not skip runtime/browser evidence because unit tests pass.
- Must not invent a second canonical route namespace such as `/api/v1/*`.
- Must not require manual user verification for acceptance.
- Must not build full production orchestration for scaffold panels beyond current UI minimums.
- Must not refactor unrelated core RAG internals unless dashboard runtime directly depends on them.
- Must not store secrets in evidence logs/screenshots.
- Must not leave visible dashboard buttons as console-only no-ops.
- Must not mark an in-scope surface/action/element as deferred without explicit user approval recorded in the issue ledger.

## Verification Strategy
> ZERO HUMAN INTERVENTION - all verification is agent-executed.
- Test decision: Audit-first tests-after using pytest, frontend build/lint, and Playwright E2E.
- QA policy: Every task has agent-executed happy and failure/degraded scenarios.
- Evidence: `.omo/evidence/task-{N}-{slug}.{ext}` plus consolidated `.omo/evidence/dashboard-runtime-audit/issue-ledger.json`.

### Human-in-the-loop scope checkpoints
> Human review controls **scope completeness**, not technical pass/fail. Agents still run all verification.
- **Checkpoint A — Post-audit scope review**: After Task 1, present the issue ledger grouped by dashboard page/workflow/action. Pause until the user confirms missing surfaces/actions/elements have been added.
- **Checkpoint B — Deferral approval**: Any `deferred_out_of_scope` issue must include `user_approved_deferral: true`, approval timestamp/summary, and rationale.
- **Checkpoint C — Final verification approval**: After F1-F4, present consolidated verification results and wait for explicit user “okay” before marking work complete.

## Execution Strategy
### Parallel Execution Waves
> Target: 5-8 tasks per wave. <3 per wave (except final) = under-splitting.
> Extract shared dependencies as Wave-1 tasks for max parallelism.

Wave 1: Task 1 audit ledger and baseline runtime evidence.
Wave 2: Tasks 2-5 foundation contracts: API base/fetch, backend route matrix, session/tenant, provider/degraded policy.
Wave 3: Tasks 6-12 feature repairs: Core RAG/history, review/admin/claims, SSE/chat, analytics, pipeline/wizard, HTMX, database/graph.
Wave 4: Tasks 13-15 frontend regression tests, backend contract tests, Playwright walkthroughs.
Wave 5: Tasks 16-18 docs/ledger alignment, final smoke bundle, cleanup/handoff.

### Dependency Matrix (full, all tasks)
- Task 1 blocks all fix tasks.
- Tasks 2-5 block Tasks 6-12.
- Task 2 blocks Tasks 6, 8, 9, 10, 11, 12, 13, 15.
- Task 3 blocks Tasks 6-12 and 14.
- Task 4 blocks Tasks 7, 8, 11, 12, 15.
- Task 5 blocks Tasks 6, 9, 10, 15.
- Tasks 6-12 block Tasks 13-15.
- Tasks 13-15 block Tasks 16-18.
- Tasks 16-18 block Final Verification Wave.

### Agent Dispatch Summary (wave → task count → categories)
- Wave 1 → 1 task → `unspecified-high`
- Wave 2 → 4 tasks → `quick`, `unspecified-high`, `deep`
- Wave 3 → 7 tasks → `unspecified-high`, `visual-engineering`, `deep`
- Wave 4 → 3 tasks → `unspecified-high`
- Wave 5 → 3 tasks → `writing`, `unspecified-high`

## TODOs
> Implementation + Test = ONE task. Never separate.
> EVERY task MUST have: Agent Profile + Parallelization + QA Scenarios.

- [x] 1. Create runtime/static dashboard issue ledger

  **What to do**: Start Docker services if available, run backend/frontend baseline checks, open dashboard pages, exercise API smokes, and create `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` with one row per confirmed/suspicious issue. Use classifications: `confirmed_runtime_failure`, `confirmed_static_contract_drift`, `suspicious_needs_reproduction`, `deferred_out_of_scope`.
  **Must NOT do**: Do not fix implementation code in this task; only capture baseline evidence and ledger rows.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Requires coordinated runtime QA, command execution, and structured evidence.
  - Skills: [`playwright-cli`] - Needed for browser walkthrough evidence if available.
  - Omitted: [`git-master`] - No git history or commits required.

  **Parallelization**: Can Parallel: NO | Wave 1 | Blocks: [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18] | Blocked By: []

  **References** (executor has NO interview context - be exhaustive):
  - Pattern: `dashboard/frontend/src/App.tsx:41-79` - visible dashboard page registry to audit.
  - Pattern: `dashboard/frontend/package.json:6-10` - frontend build/lint scripts.
  - Pattern: `pyproject.toml:104-112` - root pytest discovery excludes dashboard backend tests unless explicit path is passed.
  - Pattern: `dashboard/frontend/vite.config.ts:28-46` - dev proxy for `/api` and `/v1`.
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:66-77` - existing classification labels to preserve where relevant.
  - Test: `dashboard/frontend/e2e/history-replay.spec.ts` - existing Playwright pattern.

  **Acceptance Criteria** (agent-executable only):
  - [ ] `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` exists and contains fields `id`, `surface`, `severity`, `classification`, `static_evidence`, `runtime_evidence`, `reproduction_command`, `expected`, `actual`, `fix_area`, `regression_test`, `status`.
  - [ ] `.omo/evidence/dashboard-runtime-audit/backend-pytest.log` records `uv run pytest dashboard/backend/tests -v --block-network` output.
  - [ ] `.omo/evidence/dashboard-runtime-audit/frontend-build.log` records `cd dashboard/frontend && npm run build` output.
  - [ ] `.omo/evidence/dashboard-runtime-audit/frontend-lint.log` records `cd dashboard/frontend && npm run lint` output.
- [ ] `.omo/evidence/dashboard-runtime-audit/api-smoke.log` records status/body snippets for `/api/health`, `/v1/query`, `/v1/history`, `/v1/llm-profiles`, `/htmx/search`.
- [ ] Checkpoint A completed: user reviewed issue ledger grouped by dashboard page/workflow/action and confirmed all missing surfaces/actions/elements were added before fix tasks started.

  **QA Scenarios** (MANDATORY - task incomplete without these):
  ```
  Scenario: Baseline full dashboard audit
    Tool: Bash + Playwright
    Steps: Run backend/frontend commands, visit every App.tsx page, capture console/network/server failures into the ledger.
    Expected: Every visible failure has a ledger row with evidence path and reproduction command.
    Evidence: .omo/evidence/task-1-dashboard-audit-ledger.json

  Scenario: Human scope review checkpoint
    Tool: interactive_bash or direct user prompt
    Steps: Present issue ledger grouped by page/workflow/action to the user; ask for missing surfaces/actions/elements; add any user-identified omissions to the ledger before fixes start.
    Expected: Ledger records scope review summary and no fix task starts before checkpoint completion.
    Evidence: .omo/evidence/task-1-human-scope-checkpoint.md

  Scenario: Missing optional dependencies still audited
    Tool: Bash
    Steps: Run smoke checks without external API keys; record missing-key/provider failures as degraded-path issues, not as blocked audit execution.
    Expected: No audit step stops solely because OpenAI/Jina/local model credentials are absent.
    Evidence: .omo/evidence/task-1-dashboard-audit-degraded.log
  ```

  **Commit**: NO | Message: `n/a` | Files: [.omo/evidence/dashboard-runtime-audit/*]

- [x] 2. Normalize frontend API base routing and generic fetch behavior

  **What to do**: Fix `dashboard/frontend/src/hooks/useApi.ts` so dev and production route construction sends root `/v1/*` endpoints to `/v1/*`, not `/api/v1/*`, while preserving legacy `/api/*` calls. Centralize JSON parsing so 204/empty responses return `null` or a typed empty value without throwing. Apply the same base/fetch helper to direct V1 callers where practical without broad rewrites.
  **Must NOT do**: Do not introduce `/api/v1/*` as a new canonical namespace. Do not remove documented `/api/*` compatibility calls still used by legacy dashboard pages.

  **Recommended Agent Profile**:
  - Category: `quick` - Reason: Focused frontend API utility repair with direct tests.
  - Skills: [] - No specialized skill required.
  - Omitted: [`playwright-cli`] - Browser QA comes in later task; this task can use build/unit-style checks.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: [6,8,9,10,11,12,13,15] | Blocked By: [1]

  **References**:
  - Pattern: `dashboard/frontend/src/hooks/useApi.ts:22-35` - current API/V1 base construction bug.
  - Pattern: `dashboard/frontend/src/hooks/useApi.ts:255-260` - generic fetch wrapper chooses base by endpoint prefix.
  - Pattern: `dashboard/frontend/src/context/TenantContext.tsx:7-13` - session API base uses legacy `/api` and should remain compatibility-scoped.
  - Pattern: `dashboard/frontend/src/components/HistoryPanel.tsx:3-12` - direct V1 base helper to align or replace.
  - Pattern: `dashboard/frontend/src/components/AnalyticsPanel.tsx:3-12` - direct V1 base helper to align or replace.
  - API/Type: `dashboard/backend/main.py:3541-3542` - provider delete returns 204 No Content.

  **Acceptance Criteria**:
  - [ ] `cd dashboard/frontend && npm run build` passes.
  - [ ] `cd dashboard/frontend && npm run lint` passes.
  - [ ] A regression test or minimal typed test verifies `/v1/history` builds `/v1/history` in dev and `https://<host>:8009/v1/history` in production.
  - [ ] A regression test or mocked fetch verifies 204 responses do not throw JSON parse errors.

  **QA Scenarios**:
  ```
  Scenario: Canonical v1 URL construction
    Tool: Bash
    Steps: Run frontend tests/build with a mocked production hostname and inspect generated request URL for /v1/history.
    Expected: URL is https://<host>:8009/v1/history, never https://<host>:8009/api/v1/history.
    Evidence: .omo/evidence/task-2-api-base-routing.log

  Scenario: Empty delete response
    Tool: Bash
    Steps: Mock a 204 response through the shared fetch helper and through provider delete flow.
    Expected: Delete resolves successfully and no JSON parse error is thrown.
    Evidence: .omo/evidence/task-2-204-delete.log
  ```

  **Commit**: NO | Message: `fix(dashboard): normalize api routing` | Files: [dashboard/frontend/src/hooks/useApi.ts, dashboard/frontend/src/components/HistoryPanel.tsx, dashboard/frontend/src/components/AnalyticsPanel.tsx, frontend tests]

- [x] 3. Reconcile canonical backend route matrix and compatibility aliases

  **What to do**: Build/repair backend route implementations so canonical root `/v1/*` routes documented by tests/docs are present and return stable JSON contracts. Add compatibility only where current dashboard `/api/*` pages require it. Update FastAPI tests for exact status codes and response shapes.
  **Must NOT do**: Do not move new canonical work into `/api/*`. Do not delete working legacy endpoints before frontend callers are migrated.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: Requires route inventory, schema alignment, tests, and compatibility decisions.
  - Skills: [] - No specialized skill required.
  - Omitted: [`playwright-cli`] - API tests are primary; browser walkthrough later.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: [6,7,8,9,10,11,12,14] | Blocked By: [1]

  **References**:
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:154-182` - canonical `/v1/*` contract and `/api/*` compatibility policy.
  - Test: `tests/test_docs_consistency.py:432-443` - required documented route terms.
  - Pattern: `dashboard/backend/main.py:55-70` - FastAPI app and router registration.
  - Pattern: `dashboard/backend/main.py:192-220` - current legacy session endpoints.
  - Test: `dashboard/backend/tests/test_api_contracts.py` - canonical dashboard contract expectations.
  - Test: `dashboard/backend/tests/test_provider_config_api.py` - provider config/readiness expectations.
  - Test: `dashboard/backend/tests/test_admin_models_api.py` - admin model expectations.
  - Test: `dashboard/backend/tests/test_ingestion_review_queue_api.py` - review queue expectations.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests -v --block-network` passes.
  - [ ] `uv run pytest tests/test_docs_consistency.py -v` passes.
  - [ ] `curl -k https://localhost:8009/v1/providers` returns 200 JSON with provider list or deterministic degraded payload.
  - [ ] `curl -k https://localhost:8009/v1/providers/config` returns 200 JSON with redacted config, no secrets.
  - [ ] `curl -k -X POST https://localhost:8009/v1/providers/readiness` returns 200/422 with documented structured readiness response, not 500 for missing external keys.

  **QA Scenarios**:
  ```
  Scenario: Canonical route smoke
    Tool: Bash
    Steps: Start backend and curl /v1/documents, /v1/query, /v1/providers, /v1/providers/config, /v1/evals, /v1/traces.
    Expected: Each returns documented 2xx/structured 4xx JSON and no unhandled 500 for normal requests.
    Evidence: .omo/evidence/task-3-v1-route-smoke.log

  Scenario: Compatibility route boundary
    Tool: Bash
    Steps: Curl legacy /api/health, /api/retrieve, and /api/database/stats used by current UI.
    Expected: Legacy routes still work or return explicit compatibility/deprecation JSON; no new /api/v1 namespace is required.
    Evidence: .omo/evidence/task-3-api-compat-smoke.log

  Scenario: Missing provider or DB degraded route behavior
    Tool: Bash
    Steps: Start backend with missing external provider keys and unavailable/empty DB where safe; curl provider, query, documents, and readiness routes.
    Expected: Routes return structured degraded/not_ready/unavailable JSON or documented 503/422 responses, never unhandled 500 tracebacks for normal smoke requests.
    Evidence: .omo/evidence/task-3-degraded-route-smoke.log
  ```

  **Commit**: NO | Message: `fix(dashboard): reconcile canonical routes` | Files: [dashboard/backend/main.py, dashboard/backend/tests/*, docs if needed]

- [x] 4. Replace in-memory/partial session flow with tenant-safe session store integration

  **What to do**: Wire `dashboard/backend/session_store.py` into `dashboard/backend/main.py` session endpoints, preserving cookie behavior but enforcing tenant ownership, expiry, reload survival where DB is available, and safe in-memory fallback when DB is unavailable. Ensure frontend tenant context can create, refresh, patch, and display degraded errors clearly.
  **Must NOT do**: Do not add auth/RBAC beyond current dashboard tenant/session expectations. Do not break anonymous/default local tenant flow.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Backend lifecycle + frontend context + tests.
  - Skills: [] - No specialized skill required.
  - Omitted: [`playwright-cli`] - Full browser tenant walkthrough is in Task 15.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: [7,8,11,12,15] | Blocked By: [1]

  **References**:
  - Pattern: `dashboard/backend/main.py:155-158` - current in-memory `_sessions` and cookie name.
  - Pattern: `dashboard/backend/main.py:192-220` - current create/current/update endpoints.
  - API/Type: `dashboard/backend/session_store.py:51-58` - async session store with DB and in-memory fallback.
  - API/Type: `dashboard/backend/session_store.py:59-89` - create session behavior.
  - API/Type: `dashboard/backend/session_store.py:91-113` - tenant-aware get behavior.
  - API/Type: `dashboard/backend/session_store.py:115-175` - update/delete behavior.
  - Pattern: `dashboard/frontend/src/context/TenantContext.tsx:43-58` - frontend session request wrapper.
  - Pattern: `dashboard/frontend/src/context/TenantContext.tsx:76-137` - create/refresh/patch tenant session flow.
  - Test: `dashboard/backend/tests/test_session_state.py` - expected session CRUD contract.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_session_state.py -v --block-network` passes.
  - [ ] Session create sets `thr_session_id` cookie and returns `session.session_id`, `tenant_id`, `subject_id`, `state`, `metadata`, `expires_at`.
  - [ ] Session patch with wrong tenant returns 403 or 404 structured JSON, never mutates another tenant.
  - [ ] Browser reload preserves current tenant when DB-backed session store is available; in fallback mode, UI shows clear degraded session persistence message if persistence cannot be guaranteed.

  **QA Scenarios**:
  ```
  Scenario: Default anonymous session
    Tool: Playwright
    Steps: Visit dashboard, wait for TenantProvider initialization, switch tenant to tenant-a, reload page.
    Expected: tenant-a remains selected or a visible degraded persistence warning explains fallback behavior.
    Evidence: .omo/evidence/task-4-session-reload.png

  Scenario: Cross-tenant session isolation
    Tool: Bash
    Steps: Create two sessions with different tenants; attempt to patch tenant-b session using tenant-a header/cookie.
    Expected: Request is rejected and tenant-b state remains unchanged.
    Evidence: .omo/evidence/task-4-session-isolation.log
  ```

  **Commit**: NO | Message: `fix(dashboard): persist tenant sessions` | Files: [dashboard/backend/main.py, dashboard/backend/session_store.py, dashboard/frontend/src/context/TenantContext.tsx, dashboard/backend/tests/test_session_state.py]

- [x] 5. Implement provider profile/config/readiness graceful degradation policy

  **What to do**: Ensure provider profile, config, readiness, and active-profile flows work without external API keys by returning honest `not_ready`/`degraded` states instead of 500s. Fix frontend provider delete/readiness UX after shared 204 handling. Add redaction tests for secrets and no-network readiness tests.
  **Must NOT do**: Do not claim provider readiness unless a safe configured check actually succeeds. Do not expose API keys or secret ciphertext in responses/evidence.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Backend provider policy, frontend UX, and regression tests.
  - Skills: [] - No specialized skill required.
  - Omitted: [`playwright-cli`] - Feature browser walkthrough comes later.

  **Parallelization**: Can Parallel: YES | Wave 2 | Blocks: [6,9,10,15] | Blocked By: [1]

  **References**:
  - Pattern: `dashboard/frontend/src/components/ProvidersPage.tsx:147-158` - provider page hook operations.
  - Pattern: `dashboard/frontend/src/components/ProvidersPage.tsx:179-185` - profile list loading.
  - API/Type: `dashboard/backend/main.py:3300-3334` - tenant-scoped profile fetch/redaction flow.
  - API/Type: `dashboard/backend/main.py:3342-3538` - update flow and secret handling.
  - API/Type: `dashboard/backend/main.py:3541-3542` - delete returns 204 No Content.
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:184-194` - provider minimum implementation contract.
  - Test: `dashboard/backend/tests/test_provider_config_api.py` - provider config/readiness contract.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_provider_config_api.py -v --block-network` passes.
  - [ ] Creating/listing/updating/deleting provider profiles works with tenant header `X-Tenant-ID: default`.
  - [ ] Missing `RAG_PROVIDER_SECRET_KEY` or external provider API key returns structured degraded/not-ready JSON for readiness checks, not unhandled 500.
  - [ ] No response contains raw `api_key`, `secret_ciphertext`, or secret-like values.

  **QA Scenarios**:
  ```
  Scenario: Provider profile lifecycle without real API key
    Tool: Bash
    Steps: POST a local/placeholder provider profile, list it, run readiness, delete it.
    Expected: Lifecycle succeeds; readiness is not_ready/degraded with explanation; delete returns successful no-content handling.
    Evidence: .omo/evidence/task-5-provider-lifecycle.log

  Scenario: Secret redaction
    Tool: Bash
    Steps: Create/update a profile with an api_key-like value and inspect list/detail/readiness responses.
    Expected: No raw secret or ciphertext is present in any response/evidence.
    Evidence: .omo/evidence/task-5-provider-redaction.log
  ```

  **Commit**: NO | Message: `fix(dashboard): harden provider readiness` | Files: [dashboard/backend/main.py, dashboard/frontend/src/components/ProvidersPage.tsx, dashboard/backend/tests/test_provider_config_api.py]

- [x] 6. Repair Core RAG flow, ingestion visibility, and history replay

  **What to do**: Align Query Interface and RAG Studio with canonical query/history behavior: successful queries append history, History replay navigates and repopulates retrieval query input, ingestion/upload status remains visible with deterministic degraded states, and retrieval-only behavior is clear when no LLM provider is configured.
  **Must NOT do**: Do not require answer generation for smoke success when no provider is configured. Do not hide retrieval results behind failed generation.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Cross-page frontend state, backend query/history contracts, and tests.
  - Skills: [`playwright-cli`] - Needed for replay browser scenario.
  - Omitted: [] - No omissions beyond normal tooling.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: [13,15] | Blocked By: [1,2,3,5]

  **References**:
  - Pattern: `dashboard/frontend/src/App.tsx:63-64` - HistoryPanel replay currently passes no-op `onReplay`.
  - Pattern: `dashboard/frontend/src/components/HistoryPanel.tsx:63-91` - replay callback and route behavior.
  - Pattern: `dashboard/frontend/src/components/HistoryPanel.tsx:187-190` - UI promises queries appear here.
  - Pattern: `dashboard/frontend/src/components/RagStudio.tsx:187-203` - retrieval-only/no-provider UX.
  - Pattern: `dashboard/frontend/src/hooks/useApi.ts:97-110` - retrieval response fields include generation and verification status.
  - Test: `dashboard/frontend/e2e/history-replay.spec.ts` - existing replay coverage to extend.
  - Test: `dashboard/backend/tests/test_api_contracts.py` - query/history contract expectations.

  **Acceptance Criteria**:
  - [ ] Running a query through Query Interface or RAG Studio creates a `/v1/history` entry with query text, timestamp, result count, and stable id.
  - [ ] Clicking Replay on History navigates to retrieval/RAG page and populates the query input with the selected query.
  - [ ] If no LLM provider is configured, query flow returns retrieval results with `generation_status: not_run` or equivalent, and UI shows retrieval-only explanation.
  - [ ] Backend tests and Playwright history replay spec pass.

  **QA Scenarios**:
  ```
  Scenario: Query creates history and replay restores input
    Tool: Playwright
    Steps: Run query "dashboard smoke query", open History, click Replay on that entry.
    Expected: Retrieval page opens with input value "dashboard smoke query" and no console errors.
    Evidence: .omo/evidence/task-6-history-replay.png

  Scenario: Retrieval-only degraded answer path
    Tool: Bash + Playwright
    Steps: Run query with no external LLM provider configured.
    Expected: API returns retrieval results and explicit generation not-run/degraded status; UI renders results and clear unavailable generation message.
    Evidence: .omo/evidence/task-6-retrieval-only.log
  ```

  **Commit**: NO | Message: `fix(dashboard): restore query history replay` | Files: [dashboard/frontend/src/App.tsx, QueryInterface/RagStudio/HistoryPanel hooks, dashboard/backend/main.py, tests]

- [x] 7. Implement review queue and admin model setup contracts

  **What to do**: Align frontend hooks/types and backend routes for review queue and admin model setup. Review queue must load candidate facts, show empty state, approve/reject with reason, and refresh. Admin model setup must load model groups, validate drafts, save/reset overrides, and record audit history.
  **Must NOT do**: Do not add broad governance auth/RBAC. Do not make validation mutate provider lifecycle or call external providers.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: Governance workflows span API contracts, DB/data fallback, frontend data shapes, and tests.
  - Skills: [] - No specialized skill required.
  - Omitted: [`playwright-cli`] - Browser governance walkthrough comes in Task 15.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: [13,14,15] | Blocked By: [1,3,4]

  **References**:
  - Pattern: `dashboard/frontend/src/components/ReviewQueue.tsx:17-35` - queue load expects tenant/subject and `candidate_facts`.
  - Pattern: `dashboard/frontend/src/components/ReviewQueue.tsx:41-47` - approve/reject decision flow.
  - Pattern: `dashboard/frontend/src/components/ReviewQueue.tsx:123-135` - UI expects `document_id`, routing, and `claim_ids`.
  - Pattern: `dashboard/frontend/src/components/AdminModelSetup.tsx:32-68` - model load state and expected response shape.
  - Pattern: `dashboard/frontend/src/components/AdminModelSetup.tsx:80-115` - validate/save/reset flows.
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:56-59` - review queue and claim provenance gaps.
  - Test: `dashboard/backend/tests/test_admin_models_api.py` - admin model contract.
  - Test: `dashboard/backend/tests/test_ingestion_review_queue_api.py` - review queue contract.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests/test_admin_models_api.py dashboard/backend/tests/test_ingestion_review_queue_api.py -v --block-network` passes.
  - [ ] `/v1/admin/models` GET returns `{models: [...], audit_history: [...]}` matching frontend `AdminModelConfig` expectations.
  - [ ] `/v1/admin/models/validate`, save, and reset endpoints return structured success/errors without external provider side effects.
  - [ ] `/v1/review/queue` GET returns `{candidate_facts: [...]}` with safe defaults for `claim_ids` and `metadata.review_routing`.
  - [ ] Approve/reject endpoint updates queue item status and returns updated `candidate_fact`.

  **QA Scenarios**:
  ```
  Scenario: Empty and populated review queue
    Tool: Bash + Playwright
    Steps: Open Review Queue with empty data, then seed/mock one candidate fact and approve it with reason "reviewed source evidence".
    Expected: Empty state is clear; seeded fact renders; approval removes/updates item and displays success message.
    Evidence: .omo/evidence/task-7-review-queue.png

  Scenario: Admin model validate-save-reset
    Tool: Playwright
    Steps: Open Admin Model Setup, edit a safe config field, validate, save, reset group.
    Expected: Validation result appears, audit history updates, reset clears override; no provider lifecycle call is made.
    Evidence: .omo/evidence/task-7-admin-models.png

  Scenario: Admin model validation failure
    Tool: Playwright
    Steps: Submit an invalid override value such as a non-numeric dimension into a numeric model config field and click Validate.
    Expected: UI shows field-level validation error; no save occurs; backend returns structured validation details without mutating audit history.
    Evidence: .omo/evidence/task-7-admin-models-validation-error.png
  ```

  **Commit**: NO | Message: `fix(dashboard): wire governance panels` | Files: [dashboard/backend/main.py, dashboard/frontend/src/hooks/useApi.ts, dashboard/frontend/src/types/index.ts, ReviewQueue.tsx, AdminModelSetup.tsx, backend tests]

- [x] 8. Normalize claim evidence, citations, and chain response schemas

  **What to do**: Align backend provenance/claims responses with frontend `ClaimEvidencePage` expectations or update frontend types/rendering to match canonical backend shapes. Support list claims by tenant/status, fetch evidence/citations for a claim, and fetch chains related to the expanded claim. Empty states must be clear.
  **Must NOT do**: Do not fabricate claim/evidence relationships as real if source data is missing; use explicit synthetic/degraded labels only where fallback data is deliberately generated for local smoke.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Schema reconciliation and UI rendering across related governance surfaces.
  - Skills: [] - No specialized skill required.
  - Omitted: [] - No omissions.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: [13,14,15] | Blocked By: [1,2,3,4]

  **References**:
  - Pattern: `dashboard/frontend/src/components/ClaimEvidencePage.tsx:71-84` - hook values consumed by page.
  - Pattern: `dashboard/frontend/src/components/ClaimEvidencePage.tsx:116-132` - detail expansion fetches evidence and chains.
  - Pattern: `dashboard/frontend/src/components/ClaimEvidencePage.tsx:139-149` - filters expect `claim_id`, `parent_claim_id`, `child_claim_id`.
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:58-60` - claim-level provenance and claim-chain gaps.
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:136-143` - documented provenance/claim-chain drift.
  - Test: `dashboard/backend/tests/test_api_contracts.py` - API contract tests for claims/history where present.

  **Acceptance Criteria**:
  - [ ] Claim list endpoint returns stable claim objects with `claim_id`, status, subject/predicate/object fields or frontend is updated to canonical returned ids consistently.
  - [ ] Evidence endpoint returns evidence links with `claim_id` matching expanded claim.
  - [ ] Chains endpoint returns relation fields consumed by UI or UI maps canonical `claim_id`/`related_claim_id` to display relation.
  - [ ] Empty claims/evidence/chains render non-error empty states.
  - [ ] Regression tests cover populated and empty responses.

  **QA Scenarios**:
  ```
  Scenario: Claim details render without shape crashes
    Tool: Playwright
    Steps: Open Claims & Evidence, expand a seeded/mock claim, switch Evidence/Citations/Chains tabs.
    Expected: Each tab renders rows or clear empty state; no console errors from undefined fields.
    Evidence: .omo/evidence/task-8-claim-evidence.png

  Scenario: No claims for tenant
    Tool: Bash + Playwright
    Steps: Request claims for a tenant with no provenance rows and open page.
    Expected: API returns 200 empty list; UI shows zero counts and no error banner.
    Evidence: .omo/evidence/task-8-empty-claims.log
  ```

  **Commit**: NO | Message: `fix(dashboard): align claim evidence schemas` | Files: [dashboard/backend/main.py, dashboard/frontend/src/hooks/useApi.ts, dashboard/frontend/src/types/index.ts, ClaimEvidencePage.tsx, tests]

- [x] 9. Repair SSE streaming and bidirectional chat contracts

  **What to do**: Standardize streaming contract for `/v1/query/stream` and chat UI. Either make backend emit named `token`, `complete`, `error` SSE events matching RAG Studio, or update RAG Studio to parse canonical message events. Replace `BidirectionalChat` `/api/chat/stream` with a real canonical chat/query stream surface that supports agent selection as metadata or gracefully degrades to query stream.
  **Must NOT do**: Do not leave chat endpoint as nonexistent. Do not swallow SSE errors without visible UI state.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Backend streaming + two frontend consumers + browser failure behavior.
  - Skills: [`playwright-cli`] - Needed for stream interruption browser QA.
  - Omitted: [] - No omissions.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: [13,15] | Blocked By: [1,2,3,5]

  **References**:
  - Pattern: `dashboard/frontend/src/components/RagStudio.tsx:7-13` - current `/v1/query/stream` URL helper.
  - Pattern: `dashboard/frontend/src/components/RagStudio.tsx:61-91` - expects named `token` and `complete` events.
  - Pattern: `dashboard/frontend/src/components/RagStudio.tsx:93-106` - stream error fallback.
  - Pattern: `dashboard/frontend/src/components/BidirectionalChat.tsx:19-20` - nonexistent `/api/chat/stream` endpoint.
  - Pattern: `dashboard/frontend/src/components/BidirectionalChat.tsx:111-189` - chat EventSource parsing and error handling.
  - Test: `dashboard/backend/tests/test_api_contracts.py` - query/stream contract baseline.

  **Acceptance Criteria**:
  - [ ] `/v1/query/stream?query=smoke` emits deterministic SSE ending in complete/done event with query/result metadata or documented retrieval-only degraded payload.
  - [ ] RAG Studio streams tokens or falls back to retrieval only with clear message and no uncaught errors.
  - [ ] Bidirectional Chat no longer calls `/api/chat/stream`; it uses canonical stream or a real `/v1/chat/stream` route documented/tested if introduced.
  - [ ] Stream interruption shows visible error and preserves partial text if available.

  **QA Scenarios**:
  ```
  Scenario: RAG Studio streaming success
    Tool: Playwright
    Steps: Open RAG Studio, submit "stream smoke", wait for streaming answer or retrieval-only complete state.
    Expected: UI exits loading, displays answer or retrieval-only message, and results metadata appears.
    Evidence: .omo/evidence/task-9-rag-studio-stream.png

  Scenario: Chat stream backend unavailable
    Tool: Playwright
    Steps: Simulate/stop stream endpoint and send chat message.
    Expected: Chat shows "backend unavailable" or equivalent visible error; input recovers; no infinite spinner.
    Evidence: .omo/evidence/task-9-chat-stream-error.png
  ```

  **Commit**: NO | Message: `fix(dashboard): align streaming contracts` | Files: [dashboard/backend/main.py, RagStudio.tsx, BidirectionalChat.tsx, frontend/backend tests]

- [x] 10. Implement analytics panel backend endpoints and deterministic degraded results

  **What to do**: Add backend endpoints for every `AnalyticsPanel` engine currently visible in the UI, or constrain the UI engine list to implemented endpoints. Each endpoint must validate inputs, return deterministic JSON shape, and degrade honestly if the underlying analytics module/dependency/data is unavailable.
  **Must NOT do**: Do not build a broad analytics platform beyond endpoints required by the current panel. Do not return fake results without `degraded`/`source` metadata when using fallback data.

  **Recommended Agent Profile**:
  - Category: `deep` - Reason: Many engines, API validation, and degraded behavior.
  - Skills: [] - No specialized skill required.
  - Omitted: [`playwright-cli`] - Panel browser coverage comes after endpoints are stable.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: [13,14,15] | Blocked By: [1,2,3,5]

  **References**:
  - Pattern: `dashboard/frontend/src/components/AnalyticsPanel.tsx:16-30` - engine definition contract.
  - Pattern: `dashboard/frontend/src/components/AnalyticsPanel.tsx:99-111` - generic result renderer accepts arbitrary JSON object.
  - Pattern: `dashboard/frontend/src/components/AnalyticsPanel.tsx:219-220` - engine definitions begin here; enumerate all endpoints in this file during implementation.
  - Pattern: `src/triple_hybrid_rag/analytics/` - existing analytics module family to reuse where real implementations exist.
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:184-194` - honest readiness/error mapping guardrail.

  **Acceptance Criteria**:
  - [ ] Every visible `AnalyticsEngine.endpoint` in `AnalyticsPanel.tsx` has a backend route or is removed/hidden with an explicit unavailable state.
  - [ ] Each analytics route returns `{engine, status, degraded, inputs, result, warnings}` or equivalent documented shape.
  - [ ] Invalid input returns 422 with field-level detail, not 500.
  - [ ] Empty/no-data local environment returns 200 degraded/empty result where mathematically valid.
  - [ ] Backend tests cover at least one happy and one invalid/degraded call per engine group.

  **QA Scenarios**:
  ```
  Scenario: Analytics engine success/degraded result
    Tool: Playwright
    Steps: Open Analytics, run one representative engine from each visible group with default inputs.
    Expected: Each returns a rendered result block with status; unavailable data shows degraded warning, not crash.
    Evidence: .omo/evidence/task-10-analytics-panel.png

  Scenario: Invalid analytics input
    Tool: Bash
    Steps: POST malformed/invalid payload to one analytics route per group.
    Expected: 422 JSON with validation details; no unhandled traceback or HTML error page.
    Evidence: .omo/evidence/task-10-analytics-invalid.log
  ```

  **Commit**: NO | Message: `fix(dashboard): implement analytics endpoints` | Files: [dashboard/backend/main.py, AnalyticsPanel.tsx if needed, tests]

- [x] 11. Make pipeline export and wizard deploy real deterministic dashboard actions

  **What to do**: Replace console-only pipeline export and wizard deploy with backend-backed deterministic actions. Pipeline export must produce valid JSON downloadable/importable artifact containing nodes/edges/config metadata. Wizard deploy must persist or apply a dashboard runtime configuration draft through a safe endpoint and return audit metadata.
  **Must NOT do**: Do not implement real infrastructure deployment, background orchestration, or provider lifecycle changes. Do not leave success states based only on `console.log`.

  **Recommended Agent Profile**:
  - Category: `visual-engineering` - Reason: UI behavior, download UX, form validation, and backend actions.
  - Skills: [`playwright-cli`] - Needed for UI export/deploy evidence.
  - Omitted: [] - No omissions.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: [13,15] | Blocked By: [1,2,3,4]

  **References**:
  - Pattern: `dashboard/frontend/src/components/PipelineFlowEditor.tsx:188-192` - pipeline editor state.
  - Pattern: `dashboard/frontend/src/components/PipelineFlowEditor.tsx:396-423` - export button currently points users to console.
  - Pattern: `dashboard/frontend/src/components/WizardFlow.tsx:38-52` - wizard data shape.
  - Pattern: `dashboard/frontend/src/components/WizardFlow.tsx:54-61` - wizard step structure.
  - Pattern: `dashboard/frontend/src/components/WizardFlow.tsx:142-146` - deploy currently logs to console and marks deployed.
  - Pattern: `dashboard/backend/main.py:87-96` - request model style in backend.

  **Acceptance Criteria**:
  - [ ] Clicking Export Pipeline JSON downloads or displays a valid JSON artifact with `version`, `nodes`, `edges`, `created_at`, and `source: dashboard-pipeline-editor`.
  - [ ] Pipeline export route validates empty graph and returns 422 or a valid empty-artifact policy documented in tests.
  - [ ] Wizard deploy calls backend, persists/applies safe config draft, returns `{deployment_id, status, applied_keys, warnings, audit_record}`.
  - [ ] Wizard deploy failure path shows visible error and does not set success state.

  **QA Scenarios**:
  ```
  Scenario: Pipeline export artifact
    Tool: Playwright
    Steps: Add one node, click Export Pipeline JSON, capture downloaded/returned JSON.
    Expected: JSON parses and contains nodes/edges matching UI state; UI shows success with artifact id or filename.
    Evidence: .omo/evidence/task-11-pipeline-export.json

  Scenario: Wizard deploy validation failure
    Tool: Playwright
    Steps: Navigate to Review & Deploy with invalid/missing required fields and submit deploy.
    Expected: Backend returns validation error; UI shows error and deployed flag remains false.
    Evidence: .omo/evidence/task-11-wizard-deploy-error.png
  ```

  **Commit**: NO | Message: `fix(dashboard): back pipeline wizard actions` | Files: [dashboard/backend/main.py, PipelineFlowEditor.tsx, WizardFlow.tsx, tests]

- [x] 12. Make HTMX search, database browser, graph viewer, and GPU telemetry honest runtime surfaces

  **What to do**: Replace HTMX mock `_MOCK_HITS` search with live retrieval or explicit degraded retrieval response. Audit database browser and graph viewer tenant propagation for documents/entities/details/download/delete. Ensure GPU telemetry endpoint/UI returns real or unavailable state without crashes.
  **Must NOT do**: Do not keep HTMX returning hardcoded mock hits as if they are real. Do not permit tenant-blind destructive operations.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Multiple visible surfaces with runtime integration and tenant safety concerns.
  - Skills: [`playwright-cli`] - Needed for HTMX/UI smoke.
  - Omitted: [] - No omissions.

  **Parallelization**: Can Parallel: YES | Wave 3 | Blocks: [13,14,15] | Blocked By: [1,2,3,4]

  **References**:
  - Pattern: `dashboard/htmx/routes.py:22-27` - HTMX router and `_MOCK_HITS` start.
  - Pattern: `dashboard/htmx/routes.py:151-178` - mock relevance filtering.
  - Pattern: `dashboard/htmx/routes.py:193-213` - `/htmx/search` renders mock results.
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:49-52` - database browser/download and frontend QA findings.
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:40-42` - legacy query/graph route usage.
  - Pattern: `dashboard/frontend/src/context/TenantContext.tsx:139-147` - current tenant context value.

  **Acceptance Criteria**:
  - [ ] `/htmx/search?q=smoke` calls live retrieval or returns 200 with explicit degraded/no-backend message; no hardcoded `_MOCK_HITS` shown as real results.
  - [ ] Document details/download/delete/entity/graph data requests include tenant context or backend enforces tenant through headers/query consistently.
  - [ ] Delete/download for wrong tenant returns 403/404 structured JSON.
  - [ ] GPU telemetry page renders real metrics or an unavailable state without EventSource/fetch uncaught errors.

  **QA Scenarios**:
  ```
  Scenario: HTMX live/degraded search
    Tool: Bash
    Steps: Curl /htmx/search?q=triple-hybrid with backend DB available and unavailable.
    Expected: Available mode renders live result partial; unavailable mode renders explicit degraded message and no mock hit text from _MOCK_HITS.
    Evidence: .omo/evidence/task-12-htmx-search.html

  Scenario: Tenant-safe document access
    Tool: Bash
    Steps: Attempt document detail/download/delete with matching tenant and mismatched tenant headers.
    Expected: Matching tenant succeeds or not-found based on data; mismatched tenant is rejected and no destructive action occurs.
    Evidence: .omo/evidence/task-12-tenant-document-access.log
  ```

  **Commit**: NO | Message: `fix(dashboard): make auxiliary surfaces honest` | Files: [dashboard/htmx/routes.py, dashboard/backend/main.py, DatabaseBrowser.tsx, GraphViewer.tsx, GPUTelemetry.tsx, tests]

- [ ] 13. Add targeted frontend regression coverage for repaired broken pages

  **What to do**: Add or extend frontend tests for API routing, history replay, provider delete, review queue, admin models, claim evidence, analytics, streaming/chat, pipeline export, wizard deploy, HTMX if covered through browser test. If a test framework is missing for component/unit tests, choose the smallest dependency addition that fits Vite/React 19 and document it.
  **Must NOT do**: Do not rely only on the existing history Playwright spec. Do not add broad snapshot tests that miss API contract behavior.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Frontend test architecture and multiple regressions.
  - Skills: [`playwright-cli`] - Required for browser tests.
  - Omitted: [] - No omissions.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: [16,17,18] | Blocked By: [2,6,7,8,9,10,11,12]

  **References**:
  - Pattern: `dashboard/frontend/package.json:6-10` - currently no `test` script.
  - Pattern: `dashboard/frontend/package.json:18-31` - dev dependencies currently omit `@playwright/test`.
  - Test: `dashboard/frontend/e2e/history-replay.spec.ts` - existing E2E coverage to extend.
  - Pattern: `dashboard/frontend/src/App.tsx:41-79` - all pages requiring smoke navigation.

  **Acceptance Criteria**:
  - [ ] Frontend package has explicit test command(s) for any added frontend tests.
  - [ ] `cd dashboard/frontend && npm run lint` passes.
  - [ ] `cd dashboard/frontend && npm run build` passes.
  - [ ] `cd dashboard/frontend && npx playwright test` or `npm run test:e2e` passes.
  - [ ] Tests fail before relevant fixes or include regression assertions tied to issue ledger ids.

  **QA Scenarios**:
  ```
  Scenario: Repaired page smoke suite
    Tool: Playwright
    Steps: Run E2E suite that navigates dashboard, retrieval/history, providers, review, claims, analytics, pipeline, wizard, chat.
    Expected: No console errors and each page reaches its expected success/degraded state.
    Evidence: .omo/evidence/task-13-playwright-report.txt

  Scenario: API helper regression suite
    Tool: Bash
    Steps: Run frontend tests for URL construction and 204 handling.
    Expected: Tests assert canonical /v1 production URL and successful 204 delete flow.
    Evidence: .omo/evidence/task-13-api-helper-tests.log
  ```

  **Commit**: NO | Message: `test(dashboard): cover repaired frontend flows` | Files: [dashboard/frontend/package.json, dashboard/frontend/e2e/*, frontend test files]

- [x] 14. Add backend contract regression tests for all repaired API surfaces

  **What to do**: Extend backend pytest coverage so each fixed route has happy, invalid, degraded/no-external-key, and tenant-isolation coverage. Include analytics, pipeline export, wizard deploy, HTMX/live retrieval, provider readiness, session, review queue, admin models, claims/evidence, SSE stream, and history.
  **Must NOT do**: Do not make tests depend on live external APIs. Do not hide network calls; use `--block-network` compatible fakes/mocks.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Broad backend API contract testing.
  - Skills: [] - No specialized skill required.
  - Omitted: [`playwright-cli`] - Backend pytest only.

  **Parallelization**: Can Parallel: YES | Wave 4 | Blocks: [16,17,18] | Blocked By: [3,7,8,10,12]

  **References**:
  - Test: `dashboard/backend/tests/test_api_contracts.py` - existing canonical contract baseline.
  - Test: `dashboard/backend/tests/test_provider_config_api.py` - provider config/readiness.
  - Test: `dashboard/backend/tests/test_admin_models_api.py` - admin model setup.
  - Test: `dashboard/backend/tests/test_ingestion_review_queue_api.py` - review queue.
  - Test: `dashboard/backend/tests/test_session_state.py` - session contract.
  - Pattern: `pyproject.toml:104-112` - backend tests require explicit path.

  **Acceptance Criteria**:
  - [ ] `uv run pytest dashboard/backend/tests -v --block-network` passes.
  - [ ] Every new/changed route has at least one happy-path and one failure/degraded-path test.
  - [ ] Tenant-scoped routes include wrong-tenant tests.
  - [ ] Stream tests verify event framing and completion/error termination.
  - [ ] Analytics/pipeline/wizard tests verify validation errors return 422 structured JSON.

  **QA Scenarios**:
  ```
  Scenario: Backend dashboard contract suite
    Tool: Bash
    Steps: Run uv run pytest dashboard/backend/tests -v --block-network.
    Expected: All dashboard backend tests pass with network blocked.
    Evidence: .omo/evidence/task-14-backend-contract-tests.log

  Scenario: No external network regression
    Tool: Bash
    Steps: Run provider/readiness/query tests with network blocking enabled and no provider keys.
    Expected: Tests pass using fakes/degraded responses; no external network attempts.
    Evidence: .omo/evidence/task-14-no-network.log
  ```

  **Commit**: NO | Message: `test(dashboard): cover backend runtime contracts` | Files: [dashboard/backend/tests/*]

- [ ] 15. Execute full local runtime browser walkthrough and API smoke bundle

  **What to do**: Start infrastructure/backend/frontend, run API smoke script, run Playwright walkthroughs for every visible dashboard page, capture screenshots/traces/logs, and update issue ledger statuses to fixed/verified/deferred. This task verifies repaired behavior, not only tests.
  **Must NOT do**: Do not mark issues fixed without evidence. Do not require user manual clicking.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: End-to-end runtime orchestration and evidence collection.
  - Skills: [`playwright-cli`] - Required for browser walkthroughs.
  - Omitted: [] - No omissions.

  **Parallelization**: Can Parallel: NO | Wave 4 | Blocks: [16,17,18] | Blocked By: [6,7,8,9,10,11,12,13,14]

  **References**:
  - Pattern: `dashboard/README.md` - backend/frontend local startup and SSL notes.
  - Pattern: `dashboard/frontend/vite.config.ts:21-46` - dev server ports and proxy.
  - Pattern: `dashboard/frontend/src/App.tsx:41-79` - all visible pages to walkthrough.
  - Pattern: `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` - ledger created in Task 1 and updated by fixes.

  **Acceptance Criteria**:
  - [ ] Backend starts on port 8009 and `/api/health` returns 200.
  - [ ] Frontend starts on port 5173 and renders dashboard shell.
  - [ ] API smoke log covers expected status/body shape for every route repaired in Tasks 2-12.
  - [ ] Playwright trace/screenshot exists for each workflow group: Core RAG, Admin governance, New feature panels.
  - [ ] Issue ledger contains no `confirmed_runtime_failure` or `confirmed_static_contract_drift` rows with `status: open` for in-scope surfaces.

  **QA Scenarios**:
  ```
  Scenario: Full dashboard walkthrough
    Tool: Playwright
    Steps: Navigate every Sidebar/App.tsx page, perform one representative action per page, collect console/network errors.
    Expected: Each page reaches success or honest degraded state; no uncaught exceptions; screenshots saved.
    Evidence: .omo/evidence/task-15-full-dashboard-walkthrough.zip

  Scenario: API smoke with missing external keys
    Tool: Bash
    Steps: Run smoke script without OpenAI/Jina/local model keys.
    Expected: Optional provider/model features return degraded/not_ready states; required dashboard shell and retrieval smoke still work or explain DB-unavailable degradation.
    Evidence: .omo/evidence/task-15-api-smoke-degraded.log
  ```

  **Commit**: NO | Message: `test(dashboard): verify runtime workflows` | Files: [.omo/evidence/*, smoke scripts if added]

- [ ] 16. Update docs and implementation ledger to match repaired runtime truth

  **What to do**: Update dashboard docs and implementation ledger to reflect actual canonical routes, compatibility routes, working prototype surfaces, degraded modes, and startup/test commands. Remove or update outdated claims that conflict with repaired behavior.
  **Must NOT do**: Do not document aspirational features as implemented. Do not edit docs outside the dashboard/runtime contract area.

  **Recommended Agent Profile**:
  - Category: `writing` - Reason: Documentation and ledger alignment.
  - Skills: [] - No specialized skill required.
  - Omitted: [] - No omissions.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: [18] | Blocked By: [13,14,15]

  **References**:
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:1-12` - ledger purpose/source contract.
  - Pattern: `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:154-182` - canonical `/v1/*` and `/api/*` compatibility.
  - Pattern: `dashboard/README.md` - dashboard startup/API documentation.
  - Test: `tests/test_docs_consistency.py:489-519` - docs consistency enforcement.

  **Acceptance Criteria**:
  - [ ] `uv run pytest tests/test_docs_consistency.py -v` passes.
  - [ ] Dashboard README includes correct backend/frontend commands, route namespace policy, and degraded-mode note for missing external providers.
  - [ ] Implementation ledger no longer labels repaired surfaces as open placeholders unless still truthfully degraded/deferred.
  - [ ] Docs mention `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` as execution evidence if relevant.

  **QA Scenarios**:
  ```
  Scenario: Documentation consistency
    Tool: Bash
    Steps: Run uv run pytest tests/test_docs_consistency.py -v.
    Expected: Docs consistency suite passes.
    Evidence: .omo/evidence/task-16-docs-consistency.log

  Scenario: No aspirational docs regression
    Tool: Bash
    Steps: Search updated docs for "mock", "placeholder", "console" around repaired surfaces.
    Expected: Remaining mentions are historical/degraded/deferred only, not presented as working production behavior.
    Evidence: .omo/evidence/task-16-docs-truth-audit.log
  ```

  **Commit**: NO | Message: `docs(dashboard): align runtime contract docs` | Files: [dashboard/README.md, docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md, tests/test_docs_consistency.py if requirements changed]

- [ ] 17. Run quality gates and fix dashboard-only lint/type/build fallout

  **What to do**: Run all mandated quality gates, fix dashboard-related lint/type/build/test failures introduced by this plan, and record any unrelated pre-existing failures separately. Focus repairs on dashboard/backend/frontend files touched by Tasks 2-16.
  **Must NOT do**: Do not silence errors with broad ignores. Do not refactor unrelated core modules just to make the dashboard plan look cleaner.

  **Recommended Agent Profile**:
  - Category: `unspecified-high` - Reason: Cross-stack quality gate debugging.
  - Skills: [] - No specialized skill required.
  - Omitted: [] - No omissions.

  **Parallelization**: Can Parallel: YES | Wave 5 | Blocks: [18] | Blocked By: [13,14,15]

  **References**:
  - Pattern: `pyproject.toml:114-126` - ruff and mypy configuration.
  - Pattern: `dashboard/frontend/package.json:6-10` - frontend lint/build commands.
  - Pattern: `AGENTS.md` - repo commands and uv package-manager rule.

  **Acceptance Criteria**:
  - [ ] `uv run ruff check src/ tests/ dashboard/backend` passes or only unrelated pre-existing findings are documented with proof.
  - [ ] `uv run mypy src/` passes or only unrelated pre-existing findings are documented with proof.
  - [ ] `uv run pytest dashboard/backend/tests -v --block-network` passes.
  - [ ] `cd dashboard/frontend && npm run lint` passes.
  - [ ] `cd dashboard/frontend && npm run build` passes.
  - [ ] `cd dashboard/frontend && npx playwright test` or equivalent passes.

  **QA Scenarios**:
  ```
  Scenario: Full quality gate bundle
    Tool: Bash
    Steps: Run ruff, mypy, backend pytest, frontend lint/build, frontend E2E.
    Expected: All dashboard-related gates pass; unrelated existing failures are isolated with logs.
    Evidence: .omo/evidence/task-17-quality-gates.log

  Scenario: No broad ignore regression
    Tool: Bash
    Steps: Inspect changed lint/type configs and test skips.
    Expected: No new blanket ignores, broad test skips, or disabled checks were added to hide dashboard issues.
    Evidence: .omo/evidence/task-17-no-broad-ignores.log
  ```

  **Commit**: NO | Message: `chore(dashboard): pass runtime quality gates` | Files: [dashboard/backend/*, dashboard/frontend/*, tests/docs as needed]

- [ ] 18. Consolidate issue ledger closure and prepare execution handoff

  **What to do**: Produce final `.omo/evidence/dashboard-runtime-audit/summary.md` that maps every issue ledger row to the fixing task, regression test, and evidence file. Ensure no in-scope confirmed issue remains open. Add explicit deferred rows only for issues outside the user-confirmed dashboard rescue scope.
  **Must NOT do**: Do not hide unresolved issues. Do not mark Final Verification tasks complete; they require separate review agents and user okay.

  **Recommended Agent Profile**:
  - Category: `writing` - Reason: Evidence consolidation and execution handoff.
  - Skills: [] - No specialized skill required.
  - Omitted: [`git-master`] - No commit requested.

  **Parallelization**: Can Parallel: NO | Wave 5 | Blocks: [F1,F2,F3,F4] | Blocked By: [16,17]

  **References**:
  - Pattern: `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` - authoritative issue inventory.
  - Pattern: `.omo/evidence/dashboard-runtime-audit/` - evidence root for logs/screenshots/traces.
  - Pattern: This plan Tasks 1-17 - required mapping from issue to fix/test/evidence.

  **Acceptance Criteria**:
  - [ ] `summary.md` lists total issues by classification/severity/status.
  - [ ] Every `confirmed_runtime_failure` and `confirmed_static_contract_drift` row has `status: fixed` or `status: verified_not_reproducible` with evidence.
- [ ] Every `deferred_out_of_scope` row includes rationale and user-confirmed scope boundary.
- [ ] Every `deferred_out_of_scope` row includes `user_approved_deferral: true` and a recorded approval summary.
  - [ ] Summary links backend pytest, frontend build/lint, Playwright, API smoke, and docs consistency evidence.

  **QA Scenarios**:
  ```
  Scenario: Issue ledger closure audit
    Tool: Bash
    Steps: Run a small validation script or jq check against issue-ledger.json for open in-scope confirmed rows.
    Expected: Count of open in-scope confirmed rows is zero.
    Evidence: .omo/evidence/task-18-ledger-closure.log

  Scenario: Evidence completeness audit
    Tool: Bash
    Steps: Validate every fixed issue references at least one existing evidence path and one regression test/check.
    Expected: No broken evidence paths and no fixed issue without regression mapping.
    Evidence: .omo/evidence/task-18-evidence-completeness.log
  ```

  **Commit**: NO | Message: `n/a` | Files: [.omo/evidence/dashboard-runtime-audit/summary.md]

## Final Verification Wave (MANDATORY — after ALL implementation tasks)
> 4 review agents run in PARALLEL. ALL must APPROVE. Present consolidated results to user and get explicit "okay" before completing.
> **Do NOT auto-proceed after verification. Wait for user's explicit approval before marking work complete.**
> **Never mark F1-F4 as checked before getting user's okay.** Rejection or user feedback -> fix -> re-run -> present again -> wait for okay.
- [ ] F1. Plan Compliance Audit — oracle
- [ ] F2. Code Quality Review — unspecified-high
- [ ] F3. Real Manual QA — unspecified-high (+ playwright if UI)
- [ ] F4. Scope Fidelity Check — deep

## Commit Strategy
- Do not commit automatically unless the user explicitly asks.
- If user later asks for commits, use one cohesive commit after Final Verification approval: `fix(dashboard): restore runtime dashboard workflows`.
- Never commit secrets, generated cert keys, `.env`, or large Playwright traces unless explicitly intended evidence policy permits tracked artifacts.

## Success Criteria
- Every issue from the initial static findings is either fixed, verified not reproducible, or explicitly logged as `deferred_out_of_scope` with rationale.
- All visible dashboard navigation entries in `dashboard/frontend/src/App.tsx:41-79` render a working page, a deterministic degraded state, or an honest unavailable state with no uncaught browser errors.
- Canonical `/v1/*` routes documented in `docs/WEB_SERVER_IMPLEMENTATION_LEDGER.md:154-182` and `tests/test_docs_consistency.py:432-443` are callable and tested.
- Full local runtime evidence exists for Core RAG flow, Admin governance, and New feature panels.
