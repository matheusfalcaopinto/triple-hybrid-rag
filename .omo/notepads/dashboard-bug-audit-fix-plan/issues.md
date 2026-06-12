# Issues — dashboard-bug-audit-fix-plan


## 2026-06-02T21:34:11+00:00 - Task 1 dashboard issue ledger
- Created `.omo/evidence/dashboard-runtime-audit/issue-ledger.json` with 17 issues: {'confirmed_runtime_failure': 6, 'confirmed_static_contract_drift': 8, 'suspicious_needs_reproduction': 3}.
- Severity counts: {'critical': 7, 'high': 7, 'medium': 3}.
- HITL Checkpoint A summary is ready at `.omo/evidence/task-1-human-scope-checkpoint.md`; suspicious candidates are `needs_user_review`, not deferred.


## 2026-06-02T21:46:00+00:00 - Task 4 residual observations
- Frontend `npm run build` still fails on pre-existing dashboard contract drift in `App.tsx`, `AdminModelSetup.tsx`, `ReviewQueue.tsx`, `GPUTelemetry.tsx`, and `useApi.ts`; no new `TenantContext.tsx` diagnostics were reported.
- Full `ruff check dashboard/backend/main.py ...` remains blocked by broad pre-existing `main.py` lint issues, including undefined provider config references and legacy route lint violations; scoped `ruff check dashboard/backend/session_store.py dashboard/backend/tests/test_session_state.py` passed.

## 2026-06-02T22:15:00+00:00 - Task 2 dashboard API base/fetch issues
- DASH-AUDIT-005: Root `/v1/*` routing is fixed in the shared frontend API helper; `resolveApiUrl` no longer produces `.../v1/v1/*`.
- DASH-AUDIT-006: Empty-success JSON parsing is fixed in the shared frontend API helper; 204 and zero-length successful responses now resolve without throwing.
- Remaining build/lint failures are unrelated to this task and match the broader frontend drift reported in Task 1.

## 2026-06-02T21:52:26+00:00 - Task 3 route matrix reconciliation
- No `/api/v1/*` route decorators were found or introduced; `/api/health`, `/api/retrieve`, and `/api/database/stats` remain compatibility routes.
- LSP diagnostics still report pre-existing broad backend typing errors in `dashboard/backend/main.py` and existing test config-constructor warnings in `test_api_contracts.py`; focused route tests pass.

## 2026-06-02T21:53:12+00:00 - Task 3 verification residuals
- Required backend suite `uv run pytest dashboard/backend/tests -v --block-network` now runs past route import and contract smoke coverage, but still has 75 failures / 57 passes. The failures are outside the canonical route matrix scope, concentrated in admin model routes, Obsidian routes, wiki export routes, LLM profile lifecycle routes, tenant-policy legacy `/api/*` DB scoping, and provider-readiness policy semantics.
- Focused route matrix file `uv run pytest dashboard/backend/tests/test_api_contracts.py -v --block-network` passes 13/13, including `/v1/query`, provider matrix, no `/api/v1`, frontend-critical canonical aliases, and OpenAPI path exposure.
- Required docs suite `uv run pytest tests/test_docs_consistency.py -v` has 10 failures / 7 passes; `test_web_server_implementation_ledger_exists_and_covers_contract_surface` passes, while failures are broad pre-existing operational docs/compose/governance/frontend type-source issues outside the route ledger section touched by this task.

## 2026-06-02T00:00:00+00:00 - Task 5 provider lifecycle observations
- Focused provider config API suite passes with --block-network.
- Adjacent LLM provider profile suite still has broader contract drift unrelated to the required provider config API command, including legacy expected 200 delete JSON vs current 204 and bootstrap helper gaps.
- LSP diagnostics for dashboard/backend/main.py and ProvidersPage.tsx remain noisy with pre-existing project-wide issues; changed frontend hook has no diagnostics.

## 2026-06-02T22:20:00+00:00 - Task 7 residual observations
- Full frontend build is still blocked by unrelated `src/components/GPUTelemetry.tsx(11,11): 'GpuError' is declared but never used`; ReviewQueue/AdminModelSetup targeted TypeScript check passes.
- `dashboard/backend/main.py` LSP remains noisy with pre-existing broad errors outside Task 7, including optional router typing, ingestion chunk typing, graph object typing, provider profile config references, and missing `pynvml` import.
- Backend contract suite for admin models and review queue now passes 19/19 with one pre-existing unknown pytest mark warning.

## 2026-06-02T00:00:00+00:00 - Task 10 analytics endpoint observations
- No visible AnalyticsPanel engines were hidden or removed; all nine visible endpoints have backend coverage.
- Deliberately degraded mappings remain for Copula `gaussian`, `frank`, and `both` because the existing local copula engine supports only `clayton`, `gumbel`, and `student_t`; responses include `degraded=true`, source metadata, and warnings.
- `dashboard/backend/main.py` LSP diagnostics remain noisy with the known broad pre-existing baseline outside this task; focused analytics pytest and invalid/degraded smoke evidence pass.

## 2026-06-02T00:00:00+00:00 - Task 8 residual observations
- Full frontend `npm run build` remains blocked by pre-existing unrelated `MetricsResponse.config.ocr_mode` drift in `App.tsx` and unused `GpuError` in `GPUTelemetry.tsx`; targeted claim TypeScript check passes.
- Full `ruff check dashboard/backend/main.py` remains blocked by broad pre-existing lint/undefined-name issues outside the claim provenance route section; focused claim contract tests pass.
- LSP diagnostics for `dashboard/backend/main.py` and `dashboard/backend/tests/test_api_contracts.py` remain noisy with pre-existing project-wide basedpyright warnings/errors; changed frontend claim files are clean except an existing import-order assist in `useApi.ts`.


## 2026-06-02T23:37:24+00:00 - Task 6 residual observations
- Full frontend build remains blocked by unrelated `dashboard/frontend/src/components/GPUTelemetry.tsx(11,11): error TS6196: 'GpuError' is declared but never used`; Task 6 files are not the reported build blocker.
- Focused Playwright replay command is blocked because `@playwright/test` is not installed/resolvable from `dashboard/frontend/playwright.config.ts`; no dependency was added in Task 6 to avoid scope creep.

## 2026-06-02T23:50:00+00:00 - Task 9 residual observations
- Full frontend build remains blocked by unrelated `dashboard/frontend/src/components/GPUTelemetry.tsx(11,11): error TS6196: 'GpuError' is declared but never used`; Task 9 stream/chat files are not the reported build blocker.
- Full frontend lint remains blocked by unrelated existing errors in `AnalyticsPanel.tsx`, `ConfigPanel.tsx`, `DatabaseBrowser.tsx`, `FileUpload.tsx`, and `GPUTelemetry.tsx`; `BidirectionalChat.tsx` and `RagStudio.tsx` have no LSP diagnostics after Task 9 changes.
- The repository Vite config uses self-signed HTTPS and proxies `/v1` to `https://localhost:8009`; browser evidence used a temporary HTTP-only Vite config with `http://127.0.0.1:8009` proxy and removed it after capture.

## 2026-06-03T00:24:00+00:00 - Task 11 residual observations
- Full frontend `npm run build` still fails on unrelated `dashboard/frontend/src/components/GPUTelemetry.tsx(11,11): error TS6196: 'GpuError' is declared but never used`; Task 11 changed components have clean LSP diagnostics and targeted ESLint passes.
- Full frontend `npm run lint` still fails on unrelated existing errors in `AnalyticsPanel.tsx`, `ConfigPanel.tsx`, `DatabaseBrowser.tsx`, `FileUpload.tsx`, `GPUTelemetry.tsx`, `QueryInterface.tsx`, `TenantContext.tsx`, and `useGraphConfig.ts`.
- OpenCode `ast_grep_search` returned `Not connected` and the `ast-grep` binary is not installed; Task 11 used the requested structural-search attempt plus direct grep evidence showing no `console.log` remains in the two target components.


## 2026-06-03T00:00:00+00:00 - Task 12 residual observations
- Full frontend build now passes with only the existing Vite large chunk warning.
- LSP/biome diagnostics remain noisy for pre-existing accessibility/hook-lint findings in `DatabaseBrowser.tsx` and `GraphViewer.tsx`, and the Jinja template is misparsed as plain HTML by biome; focused TypeScript build passes.
- `dashboard/backend/main.py` still has the broad pre-existing basedpyright baseline noted by earlier tasks; Task 12 focused pytest coverage passes with network blocked.


## 2026-06-03T00:00:00+00:00 - Task 14 residual observations
- Required full backend suite `uv run pytest dashboard/backend/tests -v --block-network` still fails with 56 failed / 101 passed; failures are outside the new Task 14 regression file and concentrate in pre-existing middleware symbols, Obsidian and wiki export routes/helpers, LLM provider profile contracts, legacy tenant-policy asyncpg paths, and query answer synthesis expectations.
- The focused no-network provider/readiness/query/stream subset passes and confirms provider/readiness/query tests run under network blocking without real external provider calls.
